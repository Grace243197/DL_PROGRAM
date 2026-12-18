from pathlib import Path
import subprocess,zipfile,hashlib,sys,tempfile
import cv2
out=Path('final_release')
files=[Path(p) for p in subprocess.check_output(['git','ls-files','-z']).decode().split('\0') if p]
files=[f for f in files if (f.parts[0] not in ['docs','resources','.vscode','data','features'] or '复现说明' in f.name or '编译与交接' in f.name) and 'showcase' not in f.name and 'demo_clip' not in f.name]
# V4 and final_release are tracked now. Keep a single source of archive paths.
files=[f for f in files if f.name not in ('SHA256SUMS','pack.py')
       and f.suffix.lower() != '.zip' and not f.match('final_release/check*.png')]
assert len(files)==len(set(files))
package=out/'SET4750G_Submission.zip'
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
    hashes=[]
    for f in files:
        b=f.read_bytes()
        z.writestr(f.as_posix(),b)
        hashes.append(hashlib.sha256(b).hexdigest()+'  '+f.as_posix())
    intro=(out/'START_HERE.md').read_bytes()
    z.writestr('START_HERE.md',intro)
    hashes.append(hashlib.sha256(intro).hexdigest()+'  START_HERE.md')
    z.writestr('final_release/SHA256SUMS','\n'.join(hashes))
print(len(files),package.stat().st_size,flush=True)
with tempfile.TemporaryDirectory(dir=out) as tmp:
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None
        z.extractall(tmp)
    cap=cv2.VideoCapture(str(Path(tmp)/'reports/defense/demo_overlay.mp4'))
    n=0
    while cap.read()[0]:
        n+=1
    print('frames',n,'seconds',n/cap.get(5),flush=True)
    cap.release()
    assert n==192
    subprocess.run([sys.executable,'final_release/verify.py'],cwd=tmp,check=True)
