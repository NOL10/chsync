# backend/utils/files.py
import os, shutil, pathlib, uuid
from typing import IO

BASE_UPLOAD_DIR = "uploads"

def ensure_user_dir(username: str):
    d = os.path.join(BASE_UPLOAD_DIR, username)
    os.makedirs(d, exist_ok=True)
    return d

def save_upload_file(username: str, upload_file) -> str:
    """
    upload_file: Starlette UploadFile
    returns: absolute relative path saved (e.g. uploads/<user>/<uuid>_origname.ext)
    """
    user_dir = ensure_user_dir(username)
    fname = pathlib.Path(upload_file.filename).name
    outname = f"{uuid.uuid4().hex}_{fname}"
    outpath = os.path.join(user_dir, outname)
    with open(outpath, "wb") as f:
        shutil.copyfileobj(upload_file.file, f)
    return outpath
