"""Verify split archives and restore evidence/data/dependencies inside Docker."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def restore(root,bundle,force=False,verify_only=False):
    # Join into a temporary file; never assume all parts fit into RAM.
    with tempfile.TemporaryFile() as joined:
        digest=hashlib.sha256()
        for part in bundle['parts']:
            path=root/part['path']
            if not path.is_file() or sha(path)!=part['sha256']:
                raise ValueError('Missing/corrupt archive part: '+str(path))
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):
                    digest.update(block);joined.write(block)
        if digest.hexdigest()!=bundle['sha256']:raise ValueError('Joined archive hash mismatch')
        joined.seek(0)
        with tarfile.open(fileobj=joined,mode='r:gz') as archive:
            expected={x['path']:x for x in bundle['files']}
            seen=set()
            for member in archive:
                target=(root/member.name).resolve()
                if not target.is_relative_to(root) or not member.isfile() or member.name not in expected:
                    raise ValueError('Unexpected archive member: '+member.name)
                record=expected[member.name]
                if member.size!=record['bytes']:raise ValueError('Archive member size mismatch')
                seen.add(member.name)
                if verify_only:
                    digest=hashlib.sha256()
                    with archive.extractfile(member) as source:
                        for block in iter(lambda:source.read(1024*1024),b''):digest.update(block)
                    if digest.hexdigest()!=record['sha256']:raise ValueError('Member hash mismatch: '+member.name)
                    continue
                if target.exists() and sha(target)==record['sha256']:continue
                if target.exists() and not force:
                    raise FileExistsError('Different local file; inspect before --force: '+str(target))
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(member) as source,tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as dest:
                    tmp=Path(dest.name);shutil.copyfileobj(source,dest)
                if sha(tmp)!=record['sha256']:
                    tmp.unlink();raise ValueError('Extracted member hash mismatch: '+member.name)
                tmp.chmod(0o644);tmp.replace(target)
            if seen!=set(expected):raise ValueError('Archive member manifest incomplete')
    print('Verified' if verify_only else 'Restored',bundle['name'],len(seen),'files')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--bundle',action='append',choices=['evidence','audio','upstream'])
    p.add_argument('--list',action='store_true');p.add_argument('--force',action='store_true')
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args();root=a.root.resolve()
    manifest=json.loads((root/'handoff/manifest.json').read_text())
    for bundle in manifest['bundles']:
        if a.bundle and bundle['name'] not in a.bundle:continue
        if a.list:print(bundle['name'],len(bundle['parts']),'parts',len(bundle['files']),'files',bundle['bytes'],'bytes')
        else:restore(root,bundle,a.force,a.verify_only)


if __name__=='__main__':main()
