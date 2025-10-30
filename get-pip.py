import os
import ssl
import sys
import tempfile
from urllib.request import urlopen

# Disable certificate verification (not recommended for production)
ssl._create_default_https_context = ssl._create_unverified_context

# URL of the get-pip.py script
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

def main():
    """
    Downloads and executes the get-pip.py script to install pip.
    """
    try:
        print("Downloading get-pip.py...")
        with urlopen(GET_PIP_URL) as response:
            get_pip_content = response.read()

        # Create a temporary file to store the script
        with tempfile.NamedTemporaryFile(mode="w+", delete=False, suffix=".py") as temp_file:
            temp_file.write(get_pip_content.decode("utf-8"))
            script_path = temp_file.name

        print(f"Executing {script_path}...")
        os.system(f"{sys.executable} {script_path}")

        # Clean up the temporary file
        os.remove(script_path)

        print("pip installation complete.")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
