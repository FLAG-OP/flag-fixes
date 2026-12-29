from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import pytest
import yaml
from flag_fixes import catalog, cli, installer

ROOT = Path(__file__).resolve().parents[1]


def copy_skeleton(tmp_path):
    shutil.copytree(ROOT/'catalog/schemas', tmp_path/'catalog/schemas')
    (tmp_path/'catalog/fixes').mkdir()
    (tmp_path/'fixes').mkdir()
    shutil.copytree(ROOT/'templates', tmp_path/'templates')
    return tmp_path


def test_repository_catalog_and_pins():
    result = catalog.validate(ROOT)
    external = [m for m in catalog.load_catalog(ROOT).values() if m['source']['kind'] == 'submodule']
    assert result['fixes'] >= len(external)
    assert len(external) == 9
    assert len({m['source']['path'] for m in external}) == 8


def test_real_patch_audit(tmp_path):
    """Reproduce known imported mismatches; new unexpected drift must fail CI."""
    for m in catalog.load_catalog(ROOT).values():
        if m['source']['kind'] != 'submodule':
            continue
        if not m['targets']:
            assert m['id'] == 'cann-pow-promotion'
            assert m['installation_status'] == 'needs-adaptation'
            continue
        target = tmp_path/m['id']
        target.mkdir()
        for item in m['targets']:
            dest = target/item['path']
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/m['source']['path']/item['before_source'], dest)
        if m['installation_status'] == 'source-checked':
            result = installer.plan(ROOT, target, [m])
            assert result['deployable'] is m['deployable']
        else:
            with pytest.raises(installer.InstallError, match='Patched checksum differs'):
                installer.plan(ROOT, target, [m])
        assert not (target/'.flag-fixes-state').exists()


def test_new_local_fix_is_discovered_and_title_is_yaml_safe(tmp_path):
    root = copy_skeleton(tmp_path)
    title = 'hello: "world"\nnext line'
    cli.new_fix(root, 'sample-fix', title)
    m = catalog.load_catalog(root)['sample-fix']
    assert m['title'] == title
    assert m['source']['path'] == 'fixes/sample-fix'
    assert m['deployable'] is False
    assert catalog.validate(root)['fixes'] == 1
    with pytest.raises(catalog.CatalogError, match='already exists'):
        cli.new_fix(root, 'sample-fix', 'another')
    with pytest.raises(catalog.CatalogError):
        cli.new_fix(root, '../escape', 'bad')


def test_template_cannot_be_promoted_without_evidence(tmp_path):
    root = copy_skeleton(tmp_path)
    cli.new_fix(root, 'sample-fix', 'sample')
    file = root/'fixes/sample-fix/fix.yaml'
    data = yaml.safe_load(file.read_text())
    data['deployable'] = True
    file.write_text(yaml.safe_dump(data))
    with pytest.raises(catalog.CatalogError):
        catalog.load_catalog(root)


def test_unsafe_paths_and_symlinks(tmp_path):
    for name in ['../escape', '/absolute', 'x/../escape', 'x\\escape']:
        with pytest.raises(catalog.CatalogError):
            catalog.safe_path(tmp_path, name)
    (tmp_path/'link').symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(catalog.CatalogError):
        catalog.safe_path(tmp_path, 'link/a')


def test_template_directory_is_not_catalog_entry(tmp_path):
    root = copy_skeleton(tmp_path)
    assert catalog.load_catalog(root) == {}


def test_cli_error_is_nonzero_and_readable(capsys):
    assert cli.main(['--root', str(ROOT), 'show', 'does-not-exist']) == 2
    assert 'Unknown fix' in capsys.readouterr().err


def test_release_bundle_without_git_metadata_validates(tmp_path, capsys):
    root = copy_skeleton(tmp_path)
    cli.new_fix(root, 'sample-fix', 'sample')
    files = []
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name not in {'release-manifest.json', 'checksums.sha256'}:
            relative = path.relative_to(root).as_posix()
            files.append({'path': relative, 'sha256': catalog.sha256(path), 'size': path.stat().st_size})
    package = {
        'kind': 'source',
        'source_commit': 'bundle-test',
        'submodules': {},
        'files': files,
    }
    manifest = root / 'release-manifest.json'
    manifest.write_text(json.dumps(package, indent=2) + '\n')
    checksum_lines = [f"{catalog.sha256(root / item['path'])}  {item['path']}" for item in files]
    checksum_lines.append(f"{catalog.sha256(manifest)}  release-manifest.json")
    (root / 'checksums.sha256').write_text('\n'.join(checksum_lines) + '\n')
    assert cli.main(['--root', str(root), 'validate']) == 0
    assert json.loads(capsys.readouterr().out)['valid'] is True


def test_release_bundle_checksum_mismatch_is_rejected(tmp_path):
    root = copy_skeleton(tmp_path)
    (root / 'release-manifest.json').write_text(json.dumps({'files': [], 'submodules': {}}))
    (root / 'checksums.sha256').write_text('0' * 64 + '  release-manifest.json\n')
    with pytest.raises(catalog.CatalogError, match='checksum mismatch'):
        catalog.bundle_metadata(root)


def test_release_bundle_bytecode_entries_are_not_provenance(tmp_path):
    # 0.2.0rc3 re-test finding: a committed __pycache__/*.pyc shipped inside a
    # bundle is rewritten by CPython on first import (mtime embedded), which
    # broke every later CLI call with a checksum mismatch. Bytecode entries
    # are derivative content and must not gate bundle integrity, while real
    # file tampering is still rejected.
    root = copy_skeleton(tmp_path)
    pyc_rel = 'third_party/gatherFIX/src/__pycache__/gather.cpython-311.pyc'
    pyc = root / pyc_rel
    pyc.parent.mkdir(parents=True)
    pyc.write_bytes(b'original bytecode')
    real_rel = 'templates/fix/README.md'
    files = [
        {'path': pyc_rel, 'sha256': catalog.sha256(pyc), 'size': pyc.stat().st_size},
        {'path': real_rel, 'sha256': catalog.sha256(root / real_rel), 'size': (root / real_rel).stat().st_size},
    ]
    manifest = root / 'release-manifest.json'
    manifest.write_text(json.dumps({'kind': 'source', 'source_commit': 'bundle-test',
                                    'submodules': {}, 'files': files}, indent=2) + '\n')
    checksum_lines = [f"{item['sha256']}  {item['path']}" for item in files]
    checksum_lines.append(f"{catalog.sha256(manifest)}  release-manifest.json")
    (root / 'checksums.sha256').write_text('\n'.join(checksum_lines) + '\n')

    pyc.write_bytes(b'rewritten-by-import')
    assert catalog.bundle_metadata(root) is not None

    (root / real_rel).write_text((root / real_rel).read_text() + '# tampered\n')
    with pytest.raises(catalog.CatalogError, match='checksum mismatch'):
        catalog.bundle_metadata(root)


def test_release_bundle_installs_pinned_submodule_fix_without_git(tmp_path):
    root = copy_skeleton(tmp_path / 'manager')
    source = root / 'third_party' / 'sampleFIX'
    source.mkdir(parents=True)
    target = tmp_path / 'target'
    target.mkdir()
    target_file = target / 'src' / 'module.py'
    target_file.parent.mkdir()
    target_file.write_text('before\n')
    patch_text = '--- a/src/module.py\n+++ b/src/module.py\n@@ -1 +1 @@\n-before\n+after\n'
    (source / 'fix.patch').write_text(patch_text)
    (source / 'verify.py').write_text('print("bundle submodule fix verified")\n')
    before = catalog.sha256(target_file)
    after = hashlib.sha256(b'after\n').hexdigest()
    manifest = {
        'schema_version': 1, 'template_version': 1, 'id': 'sample-submodule',
        'title': 'sample submodule', 'owner': 'test', 'status': 'active',
        'deployable': True,
        'source': {'kind': 'submodule', 'path': 'third_party/sampleFIX',
                   'commit': '1' * 40, 'repository': 'https://example.invalid/sampleFIX'},
        'target': {'package': 'flag_gems', 'baseline_version': 'test', 'baseline_commit': 'test'},
        'patches': [{'path': 'fix.patch', 'sha256': catalog.sha256(source / 'fix.patch')}],
        'targets': [{'path': 'src/module.py', 'before_sha256': before, 'after_sha256': after}],
        'backends': ['test'], 'requires': [], 'conflicts': [],
        'validation': {'hardware_status': 'passed', 'evidence': ['test'],
                       'commands': [{'name': 'verify', 'script': 'verify.py', 'level': 'regression'}]},
    }
    (root / 'catalog/fixes/sample-submodule.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
    files = []
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name not in {'release-manifest.json', 'checksums.sha256'}:
            relative = path.relative_to(root).as_posix()
            files.append({'path': relative, 'sha256': catalog.sha256(path), 'size': path.stat().st_size})
    package = {'kind': 'source', 'source_commit': 'bundle-test',
               'submodules': {'third_party/sampleFIX': '1' * 40}, 'files': files}
    release_manifest = root / 'release-manifest.json'
    release_manifest.write_text(json.dumps(package, indent=2) + '\n')
    checksums = [f"{catalog.sha256(root / item['path'])}  {item['path']}" for item in files]
    checksums.append(f"{catalog.sha256(release_manifest)}  release-manifest.json")
    (root / 'checksums.sha256').write_text('\n'.join(checksums) + '\n')

    loaded = catalog.load_catalog(root)['sample-submodule']
    catalog.verify_source(root, loaded)
    result = installer.apply(root, target, [loaded])
    assert target_file.read_text() == 'after\n'
    assert result['state'] == 'installed'
    installer.rollback(target)
    assert target_file.read_text() == 'before\n'


def test_dependency_selection_and_cycle():
    manifests = {'a': {'requires':['b'], 'conflicts':[]}, 'b': {'requires':[], 'conflicts':[]}}
    assert catalog.select(manifests, ['a','b']) == [manifests['b'], manifests['a']]
    with pytest.raises(catalog.CatalogError, match='required'):
        catalog.select(manifests, ['a'])
    manifests['b']['requires'] = ['a']
    with pytest.raises(catalog.CatalogError, match='cycle'):
        catalog.select(manifests, ['a','b'])


def test_show_does_not_require_selecting_dependencies(tmp_path, capsys):
    root = copy_skeleton(tmp_path)
    cli.new_fix(root, 'first', 'first')
    cli.new_fix(root, 'second', 'second')
    file = root/'fixes/first/fix.yaml'
    m = yaml.safe_load(file.read_text()); m['requires'] = ['second']; file.write_text(yaml.safe_dump(m))
    assert cli.main(['--root', str(root), 'show', 'first']) == 0
    assert json.loads(capsys.readouterr().out)['requires'] == ['second']


def test_verify_uses_selected_target_and_reports_script_failure(tmp_path, capsys):
    root = copy_skeleton(tmp_path/'manager')
    cli.new_fix(root, 'sample-fix', 'sample')
    source = root/'fixes/sample-fix'
    target = tmp_path/'target'
    (target/'src').mkdir(parents=True)
    file = target/'src/fixed_module.py'; file.write_text('fixed\n')
    (source/'tests/verify.py').write_text(
        'import os, sys\nfrom pathlib import Path\n'
        'assert (Path(os.environ["PYTHONPATH"].split(os.pathsep)[0])/"fixed_module.py").read_text() == "fixed\\n"\n'
        'print("selected target verified")\nsys.exit(7)\n')
    manifest_file = source/'fix.yaml'
    manifest = yaml.safe_load(manifest_file.read_text())
    manifest['targets'] = [{'path':'src/fixed_module.py', 'before_sha256':'0'*64, 'after_sha256':catalog.sha256(file)}]
    manifest['validation']['commands'] = [{'name':'failure', 'script':'tests/verify.py', 'level':'regression'}]
    manifest_file.write_text(yaml.safe_dump(manifest))
    code = cli.main(['--root',str(root),'verify','sample-fix','--target',str(target),'--python',sys.executable])
    assert code == 1
    result = json.loads(capsys.readouterr().out)
    assert result['passed'] is False
    assert result['results'][0]['returncode'] == 7
    assert result['results'][0]['stdout'].strip() == 'selected target verified'
    assert result['source_dirty'] is True
    assert not (target/'.flag-fixes-state').exists()
    assert yaml.safe_load(manifest_file.read_text())['validation']['hardware_status'] == 'unverified'

def verify_probe_root(tmp_path):
    root = copy_skeleton(tmp_path/'manager')
    cli.new_fix(root, 'sample-fix', 'sample')
    source = root/'fixes/sample-fix'
    target = tmp_path/'target'
    (target/'src').mkdir(parents=True)
    file = target/'src/fixed_module.py'; file.write_text('fixed\n')
    (source/'tests/verify.py').write_text(
        'import os\nprint(os.environ.get("FLAG_FIXES_COMMAND_TIMEOUT"))\n')
    manifest = yaml.safe_load((source/'fix.yaml').read_text())
    manifest['targets'] = [{'path':'src/fixed_module.py','before_sha256':'0'*64,'after_sha256':catalog.sha256(file)}]
    manifest['validation']['commands'] = [
        {'name':'probe','script':'tests/verify.py','level':'regression','timeout_seconds':900}]
    (source/'fix.yaml').write_text(yaml.safe_dump(manifest))
    return root, target


def test_verify_tells_the_command_how_much_time_it_has(tmp_path, capsys):
    """A command that starts worker processes gets the budget, so it can end them before verify kills it."""
    root, target = verify_probe_root(tmp_path)
    argv = ['--root',str(root),'verify','sample-fix','--target',str(target),'--python',sys.executable]
    assert cli.main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['passed'] is True
    assert result['results'][0]['stdout'].strip() == '900'  # the declared timeout_seconds
    assert cli.main([*argv,'--timeout','12']) == 0
    assert json.loads(capsys.readouterr().out)['results'][0]['stdout'].strip() == '12'  # the CLI override


def test_install_and_test_rolls_back_new_install(tmp_path, monkeypatch):
    manifest = catalog.load_catalog(ROOT)['reranker-last-token-logits']
    target = tmp_path / 'target'
    source_file = ROOT / manifest['source']['path'] / manifest['targets'][0]['after_source']
    target_file = target / manifest['targets'][0]['path']
    target_file.parent.mkdir(parents=True)
    shutil.copyfile(source_file, target_file)
    subprocess.run(
        ['git', 'apply', '--reverse', str(ROOT / manifest['source']['path'] / manifest['patches'][0]['path'])],
        cwd=target,
        check=True,
    )
    before = target_file.read_bytes()
    monkeypatch.setattr(cli, 'verify', lambda *args, **kwargs: {
        'fix': manifest['id'], 'passed': True, 'results': []
    })
    result = cli.install_and_test(ROOT, target, manifest, sys.executable)
    assert result['verification']['passed'] is True
    assert result['rolled_back'] is True
    assert target_file.read_bytes() == before
    assert installer.status(target)['transactions'] == []


def test_install_and_test_rolls_back_when_verification_fails(tmp_path, monkeypatch):
    manifest = catalog.load_catalog(ROOT)['reranker-last-token-logits']
    target = tmp_path / 'target'
    source_file = ROOT / manifest['source']['path'] / manifest['targets'][0]['after_source']
    target_file = target / manifest['targets'][0]['path']
    target_file.parent.mkdir(parents=True)
    shutil.copyfile(source_file, target_file)
    subprocess.run(
        ['git', 'apply', '--reverse', str(ROOT / manifest['source']['path'] / manifest['patches'][0]['path'])],
        cwd=target,
        check=True,
    )
    before = target_file.read_bytes()
    monkeypatch.setattr(cli, 'verify', lambda *args, **kwargs: {
        'fix': manifest['id'], 'passed': False, 'results': [{'returncode': 7}]
    })
    result = cli.install_and_test(ROOT, target, manifest, sys.executable)
    assert result['verification']['passed'] is False
    assert result['rolled_back'] is True
    assert target_file.read_bytes() == before
    assert installer.status(target)['transactions'] == []


def test_install_and_test_cli_propagates_verification_failure(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, 'install_and_test', lambda *args, **kwargs: {
        'fix': 'reranker-last-token-logits',
        'verification': {'passed': False},
    })
    code = cli.main([
        '--root', str(ROOT), 'install-and-test', 'reranker-last-token-logits',
        '--target', str(tmp_path), '--python', sys.executable,
    ])
    assert code == 1
    assert json.loads(capsys.readouterr().out)['verification']['passed'] is False
