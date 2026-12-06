# Source this to point the Kaggle CLI at the second account (muhammadmobeennasir); token in ~/.kaggle2 (never print it).
S=/c/Users/dell/.kaggle2home; mkdir -p $S/.kaggle; cp -u /c/Users/dell/.kaggle2/access_token $S/.kaggle/
export HOME=$S USERPROFILE=$(cygpath -w $S) KAGGLE_CONFIG_DIR=$(cygpath -w $S/.kaggle) PYTHONIOENCODING=utf-8 PYTHONUTF8=1
K2=/c/Users/dell/.local/bin/kaggle.exe
