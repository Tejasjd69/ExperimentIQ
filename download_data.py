import kagglehub
import shutil
import os
import sys

# Optional: try installing kagglehub if not found
try:
    import kagglehub
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "kagglehub"])
    import kagglehub

print("Downloading dataset...")
path = kagglehub.dataset_download("faviovaz/marketing-ab-testing")
print("Path to dataset files:", path)

# Find the csv file inside the path
for file in os.listdir(path):
    if file.endswith(".csv"):
        src = os.path.join(path, file)
        dst = r"C:\Users\siddh\.gemini\antigravity\scratch\ab-testing-project\data\marketing_AB.csv"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        print(f"Copied {file} to {dst}")
