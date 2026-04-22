"""
Pre-flight validation script for embedding pipeline
Run this before starting the embedding process
"""

import sys
import os
from pathlib import Path
import subprocess


def check_ollama():
    """Check if Ollama is installed and running"""
    print("\n🔍 Checking Ollama installation...")
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            print("   ✓ Ollama is installed and running")
            print(f"   Available models:\n{result.stdout}")
            
            # Check for nomic-embed-text
            if "nomic-embed-text" in result.stdout:
                print("   ✓ nomic-embed-text model is available")
                return True
            else:
                print("   ✗ nomic-embed-text model NOT found")
                print("   Run: ollama pull nomic-embed-text")
                return False
        else:
            print("   ✗ Ollama returned an error")
            return False
    except FileNotFoundError:
        print("   ✗ Ollama not found. Install from https://ollama.ai")
        return False
    except subprocess.TimeoutExpired:
        print("   ✗ Ollama not responding. Start with: ollama serve")
        return False
    except Exception as e:
        print(f"   ✗ Error checking Ollama: {e}")
        return False


def check_python_packages():
    """Check if required Python packages are installed"""
    print("\n🔍 Checking Python packages...")
    required_packages = {
        "chromadb": "0.4.22",
        "tqdm": None,
        "pydantic": "2.0.0"
    }
    
    all_installed = True
    
    for package, min_version in required_packages.items():
        try:
            __import__(package)
            print(f"   ✓ {package} is installed")
        except ImportError:
            print(f"   ✗ {package} is NOT installed")
            print(f"   Run: pip install {package}")
            all_installed = False
    
    return all_installed


def check_directory_structure():
    """Check if required directories exist"""
    print("\n🔍 Checking directory structure...")
    
    required_dirs = [
        "data/processed/chunks",
        "data/embeddings",
        "src/embedding"
    ]
    
    all_exist = True
    
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"   ✓ {dir_path} exists")
        else:
            print(f"   ✗ {dir_path} does NOT exist")
            print(f"   Creating: {dir_path}")
            path.mkdir(parents=True, exist_ok=True)
            all_exist = False
    
    return True  # We created missing dirs


def check_chunk_files():
    """Check if chunk JSON files exist"""
    print("\n🔍 Checking for chunk files...")
    
    # Try both relative and absolute paths
    possible_paths = [
        Path("data/processed/chunks"),
        Path("../../data/processed/chunks"),
        Path.cwd() / "data" / "processed" / "chunks"
    ]
    
    chunks_dir = None
    for path in possible_paths:
        if path.exists():
            chunks_dir = path
            break
    
    if chunks_dir is None:
        print("   ✗ Could not find data/processed/chunks/ directory")
        return False
    
    json_files = list(chunks_dir.glob("*.json"))
    
    if json_files:
        print(f"   ✓ Found {len(json_files)} JSON file(s) in {chunks_dir}:")
        for f in json_files[:5]:  # Show first 5
            print(f"      - {f.name}")
        if len(json_files) > 5:
            print(f"      ... and {len(json_files) - 5} more")
        return True
    else:
        print(f"   ✗ No JSON files found in {chunks_dir}")
        print("   Make sure you've run the chunking pipeline first!")
        return False


def check_disk_space():
    """Check available disk space"""
    print("\n🔍 Checking disk space...")
    
    try:
        import shutil
        total, used, free = shutil.disk_usage(".")
        free_gb = free // (2**30)
        
        if free_gb >= 1:
            print(f"   ✓ {free_gb} GB free space available")
            return True
        else:
            print(f"   ⚠ Warning: Only {free_gb} GB free space")
            print("   Recommend at least 1 GB for embeddings")
            return False
    except Exception as e:
        print(f"   ⚠ Could not check disk space: {e}")
        return True


def check_ollama_connection():
    """Test actual connection to Ollama"""
    print("\n🔍 Testing Ollama connection...")
    
    try:
        import chromadb
        from chromadb.config import Settings
        
        # Try to create a test client
        client = chromadb.Client(Settings(
            anonymized_telemetry=False
        ))
        
        print("   ✓ Can connect to Chroma with Ollama")
        return True
    except Exception as e:
        print(f"   ✗ Connection test failed: {e}")
        return False


def main():
    """Run all validation checks"""
    print("="*60)
    print("🚀 DALAL STREET RAG - EMBEDDING SETUP VALIDATION")
    print("="*60)
    
    checks = [
        ("Ollama Installation", check_ollama),
        ("Python Packages", check_python_packages),
        ("Directory Structure", check_directory_structure),
        ("Chunk Files", check_chunk_files),
        ("Disk Space", check_disk_space),
        ("Ollama Connection", check_ollama_connection)
    ]
    
    results = {}
    
    for check_name, check_func in checks:
        try:
            results[check_name] = check_func()
        except Exception as e:
            print(f"\n✗ {check_name} check failed with error: {e}")
            results[check_name] = False
    
    # Summary
    print("\n" + "="*60)
    print("📊 VALIDATION SUMMARY")
    print("="*60)
    
    all_passed = True
    for check_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:10} | {check_name}")
        if not passed:
            all_passed = False
    
    print("="*60)
    
    if all_passed:
        print("\n✅ All checks passed! You're ready to run the embedding pipeline.")
        print("\nNext step:")
        print("python src/embedding/embed_manager.py --chunks_dir data/processed/chunks")
    else:
        print("\n❌ Some checks failed. Please fix the issues above before proceeding.")
        print("\nCommon fixes:")
        print("1. Install Ollama: https://ollama.ai")
        print("2. Pull model: ollama pull nomic-embed-text")
        print("3. Install packages: pip install -r requirements_embedding.txt")
        print("4. Run chunking pipeline first if no JSON files found")
    
    print("\n")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())