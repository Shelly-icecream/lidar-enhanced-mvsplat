"""Check the eight ablation configurations and optionally locate trainval data.

No model construction, GPU job, data download or environment installation.
The resolved configurations saved here use max_steps=1 for validation only.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def search_data(roots, seconds=30, max_depth=6):
    started = time.monotonic()
    matches, searched = [], []
    prune = {'.git', '.cache', '.local', '.npm', '.conda', 'node_modules',
             'miniconda3', 'anaconda3', 'miniforge3', 'site-packages'}
    seen = set()
    for candidate in roots:
        base = Path(candidate)
        if not base.is_dir():
            continue
        resolved = str(base.resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        searched.append(str(base))
        for current, dirs, files in os.walk(base, followlinks=False):
            if time.monotonic() - started >= seconds:
                return {'searched_roots': searched, 'matches': matches, 'timed_out': True,
                        'limits': f'{seconds}s, depth {max_depth}, no symlink traversal, inaccessible paths skipped'}
            current = Path(current)
            depth = len(current.relative_to(base).parts)
            for name in dirs + files:
                if 'trainval' in name.lower():
                    path = current / name
                    matches.append({
                        'path': str(path),
                        'kind': ('metadata_directory' if path.is_dir() and (path / 'scene.json').is_file()
                                 else 'directory' if path.is_dir() else 'file_or_archive'),
                    })
                    if len(matches) >= 256:
                        return {'searched_roots': searched, 'matches': matches, 'truncated': True}
            dirs[:] = [] if depth >= max_depth else [name for name in dirs if name not in prune]
    return {'searched_roots': searched, 'matches': matches, 'timed_out': False,
            'limits': f'{seconds}s, depth {max_depth}, no symlink traversal, inaccessible paths skipped'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root')
    parser.add_argument('--search-data', action='store_true')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    output = project / 'outputs/setup_checks' / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC')
    output.mkdir(parents=True, exist_ok=False)
    report = {'purpose': 'configuration_preflight_not_training', 'configuration_checks': []}
    with initialize_config_dir(version_base=None, config_dir=str(project / 'config')):
        for d, c, b in [(0,0,0),(1,0,0),(0,1,0),(1,1,0),(0,0,1),(1,0,1),(0,1,1),(1,1,1)]:
            group = f'E{d}{c}{b}'
            cfg = compose(config_name='main', overrides=[f'+experiment={group}', 'trainer.max_steps=1'])
            flat = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
            expected = {'mse', 'lpips'} | ({'lidar_inverse_depth'} if d else set()) | ({'context_rgb'} if c else set())
            assert set(flat['loss']) == expected, (group, flat['loss'])
            assert flat['loss']['mse']['weight'] == 1.0
            assert flat['loss']['lpips'] == {'weight': 0.05, 'apply_after_step': 0}
            if d:
                assert flat['loss']['lidar_inverse_depth'] == {'weight': 1.0, 'beta': 0.01}
            if c:
                assert flat['loss']['context_rgb'] == {'weight': 1.0}
            assert flat['model']['encoder']['use_lidar_bias_train'] == bool(b)
            assert flat['model']['encoder']['use_lidar_bias_test'] is False
            assert flat['model']['encoder']['frozen_params'] == []
            assert flat['dataset']['load_lidar_depth'] == bool(d or b)
            assert flat['dataset']['version'] == 'v1.0-trainval'
            assert len(flat['dataset']['camera_names']) == 6
            assert flat['train']['run_validation'] is False
            assert flat['wandb']['mode'] == 'offline'
            assert flat['checkpointing']['resume'] is False
            OmegaConf.save(cfg, output / f'{group}_configuration_check_only.yaml', resolve=True)
            report['configuration_checks'].append({'group': group, 'losses': sorted(expected),
                                                    'B_train': bool(b), 'status': 'passed'})
            print('CONFIG_MATRIX', group, sorted(expected), 'B_train=', bool(b), 'PASS')
        unset = compose(config_name='main', overrides=['+experiment=E000'])
        assert unset.trainer.max_steps is None, 'Explicit uniform training budget must be required'

    configured = Path(args.data_root) if args.data_root else Path(flat['dataset']['root'])
    data_root = configured if configured.is_absolute() else project / configured
    report['data_root'] = str(data_root)
    report['resolved_data_root'] = str(data_root.resolve())
    report['data_root_entries'] = sorted(p.name for p in data_root.iterdir()) if data_root.is_dir() else []
    report['trainval_metadata_files_present'] = {
        name: (data_root / 'v1.0-trainval' / name).is_file()
        for name in ['scene.json', 'sample.json', 'sample_data.json', 'sample_annotation.json']
    }
    report['metadata_presence_is_not_full_dataset_integrity'] = True
    disk = shutil.disk_usage(data_root if data_root.exists() else project)
    report['free_disk_gib'] = round(disk.free / 1024 ** 3, 2)
    if args.search_data:
        report['data_search'] = search_data([
            data_root.resolve(), Path.home(), Path('/data'), Path('/datasets'), Path('/mnt'),
            Path('/media'), Path('/workspace'), Path('/share'), Path('/shared'), Path('/nas'),
        ])
    path = output / 'setup_report.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('DATA_ROOT', report['resolved_data_root'])
    print('DATA_ROOT_ENTRIES', report['data_root_entries'])
    print('TRAINVAL_METADATA', report['trainval_metadata_files_present'])
    print('FREE_DISK_GIB', report['free_disk_gib'])
    if args.search_data:
        print('DATA_SEARCH', json.dumps(report['data_search'], ensure_ascii=False))
    print('SETUP_REPORT', path)
    print('ALL_CONFIGS_PASSED; no training was started')


if __name__ == '__main__':
    main()
