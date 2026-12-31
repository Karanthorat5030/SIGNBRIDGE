import subprocess, sys, zipfile, pathlib
raw = pathlib.Path("dataset/raw")
if len(sys.argv) > 1:  # manual ZIP
    zipfile.ZipFile(sys.argv[1]).extractall(raw)
else:  # needs %USERPROFILE%\.kaggle\kaggle.json
    subprocess.run(["kaggle","datasets","download","-d","prathumarikeri/indian-sign-language-isl","-p",str(raw),"--unzip"], check=True)
