#!/usr/bin/env python3
import sys
import subprocess

def main():
    print("=== Personal Expense Tracker Startup & Test Runner ===")
    
    # 1. Install dependencies if needed
    print("Installing dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

    # 2. Run pytest
    print("\nRunning test suite with pytest...")
    result = subprocess.run(["pytest", "-v"])
    if result.returncode != 0:
        print("\n❌ Tests failed!")
        sys.exit(result.returncode)
    
    print("\n✅ All tests passed successfully!")
    print("\nTo start the development server, run:")
    print("uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000")

if __name__ == "__main__":
    main()
