
import os
from pathlib import Path

# @classmethod 表示类方法， 可用类名直接调用
type2extensions = {
    'tif':['tif','tiff'],
    'img':['png','jpeg','jpg'],
    'npy':['npy'],
    'dm':['dm4', 'dm3']
}

def get_extensions_by_type(file_type):
    return type2extensions[file_type]
    
# '/home/User/Documents' -> /home/User
# '/home/User/Documents/file.txt' -> /home/User/Documents
# 'file.txt' -> ''
def getDirName(path):
    return os.path.dirname(path)

# '/home/User/Documents' -> Documents
# '/home/User/Documents/file.txt' -> file.txt
# 'file.txt' -> file.txt
def getFileName(path):
    return os.path.basename(path)

# if your file has multiple extensions .stem will only remove the last extension. 
# '/root/dir/sub/file.ext' -> 'file'
# 'file.tar.gz' -> 'file.tar'
def getFileNameWithoutExtension(path):
    return Path(path).stem

# If the filename has multiple dots, only the extension after the last one is removed. 
# "/path/to/some/file.txt" -> "/path/to/some/file"
# "/path/to/some/file.txt.zip.asc" -> "/path/to/some/file.txt.zip"
def removeExtension(path):
    return os.path.splitext(path)[0]

def findAllFile(base_dir, extensions):
    files = []
    for root, ds, fs in os.walk(base_dir):
        for f in fs:
            if f.endswith(tuple(extensions)):
                fullname = os.path.join(root, f)
                files.append(fullname)
    return files