#!/usr/bin/env python3
"""
File Helpers - Common file operations

Utilities for:
- Safe file I/O (JSON, text)
- Directory management
- File discovery and validation
- Path manipulation
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime


def ensure_directory(path: Path) -> Path:
    """
    Ensure directory exists, create if needed
    
    Args:
        path: Directory path
    
    Returns:
        Path object (for chaining)
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_read_json(file_path: Path) -> Optional[Dict]:
    """
    Safely read JSON file with error handling
    
    Args:
        file_path: Path to JSON file
    
    Returns:
        Parsed JSON dict or None if failed
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"⚠️ File not found: {file_path}")
        return None
    except json.JSONDecodeError as e:
        print(f"⚠️ Invalid JSON in {file_path}: {e}")
        return None
    except Exception as e:
        print(f"⚠️ Error reading {file_path}: {e}")
        return None


def safe_write_json(
    data: Any,
    file_path: Path,
    indent: int = 2,
    ensure_ascii: bool = False
) -> bool:
    """
    Safely write JSON file with error handling
    
    Args:
        data: Data to serialize
        file_path: Output path
        indent: JSON indentation (default 2)
        ensure_ascii: If False, allows Unicode (default False)
    
    Returns:
        True if successful, False otherwise
    """
    try:
        file_path = Path(file_path)
        ensure_directory(file_path.parent)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii)
        
        return True
    
    except Exception as e:
        print(f"⚠️ Error writing {file_path}: {e}")
        return False


def safe_read_text(file_path: Path) -> Optional[str]:
    """
    Safely read text file with error handling
    
    Args:
        file_path: Path to text file
    
    Returns:
        File contents as string or None if failed
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print(f"⚠️ File not found: {file_path}")
        return None
    except Exception as e:
        print(f"⚠️ Error reading {file_path}: {e}")
        return None


def safe_write_text(text: str, file_path: Path) -> bool:
    """
    Safely write text file with error handling
    
    Args:
        text: Text content
        file_path: Output path
    
    Returns:
        True if successful, False otherwise
    """
    try:
        file_path = Path(file_path)
        ensure_directory(file_path.parent)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(text)
        
        return True
    
    except Exception as e:
        print(f"⚠️ Error writing {file_path}: {e}")
        return False


def find_files(
    directory: Path,
    pattern: str = "*",
    recursive: bool = False
) -> List[Path]:
    """
    Find files matching pattern
    
    Args:
        directory: Directory to search
        pattern: Glob pattern (e.g., "*.json", "FY*.txt")
        recursive: If True, search subdirectories
    
    Returns:
        List of matching file paths
    """
    directory = Path(directory)
    
    if not directory.exists():
        return []
    
    if recursive:
        return sorted(directory.rglob(pattern))
    else:
        return sorted(directory.glob(pattern))


def get_file_size(file_path: Path) -> int:
    """
    Get file size in bytes
    
    Args:
        file_path: Path to file
    
    Returns:
        File size in bytes, or 0 if file doesn't exist
    """
    try:
        return Path(file_path).stat().st_size
    except:
        return 0


def get_file_age(file_path: Path) -> Optional[float]:
    """
    Get file age in seconds since modification
    
    Args:
        file_path: Path to file
    
    Returns:
        Age in seconds, or None if file doesn't exist
    """
    try:
        mtime = Path(file_path).stat().st_mtime
        return datetime.now().timestamp() - mtime
    except:
        return None


def backup_file(file_path: Path, backup_suffix: str = ".bak") -> Optional[Path]:
    """
    Create backup of file
    
    Args:
        file_path: File to backup
        backup_suffix: Suffix for backup file (default ".bak")
    
    Returns:
        Path to backup file, or None if failed
    """
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            return None
        
        backup_path = file_path.with_suffix(file_path.suffix + backup_suffix)
        shutil.copy2(file_path, backup_path)
        
        return backup_path
    
    except Exception as e:
        print(f"⚠️ Error backing up {file_path}: {e}")
        return None


def clean_directory(
    directory: Path,
    pattern: str = "*",
    dry_run: bool = True
) -> List[Path]:
    """
    Clean files matching pattern from directory
    
    Args:
        directory: Directory to clean
        pattern: Glob pattern (default all files)
        dry_run: If True, just list files without deleting
    
    Returns:
        List of files deleted (or would be deleted if dry_run)
    """
    files = find_files(directory, pattern)
    
    if dry_run:
        print(f"DRY RUN - Would delete {len(files)} files:")
        for f in files:
            print(f"  • {f}")
        return files
    
    deleted = []
    for file_path in files:
        try:
            file_path.unlink()
            deleted.append(file_path)
        except Exception as e:
            print(f"⚠️ Error deleting {file_path}: {e}")
    
    return deleted


def discover_companies(structured_dir: Path) -> List[str]:
    """
    Discover companies from structured directory
    
    Args:
        structured_dir: Directory with company subdirectories
    
    Returns:
        Sorted list of company names
    """
    structured_dir = Path(structured_dir)
    
    if not structured_dir.exists():
        return []
    
    companies = []
    for item in structured_dir.iterdir():
        if item.is_dir():
            companies.append(item.name)
    
    return sorted(companies)


def validate_company_files(
    company_dir: Path,
    required_files: List[str]
) -> Dict[str, bool]:
    """
    Validate that all required files exist for a company
    
    Args:
        company_dir: Company directory
        required_files: List of required filenames
    
    Returns:
        Dict mapping filename to existence status
    """
    company_dir = Path(company_dir)
    
    return {
        filename: (company_dir / filename).exists()
        for filename in required_files
    }


def get_company_file_paths(
    company_name: str,
    structured_dir: Path,
    text_sections_dir: Path
) -> Dict[str, Path]:
    """
    Get all file paths for a company
    
    Args:
        company_name: Company name
        structured_dir: Structured financials directory
        text_sections_dir: Text sections directory
    
    Returns:
        Dict with file paths
    """
    structured_dir = Path(structured_dir)
    text_sections_dir = Path(text_sections_dir)
    
    paths = {
        "company_dir": structured_dir / company_name,
        "text_dir": text_sections_dir / company_name,
        "financials": {},
        "text_sections": {}
    }
    
    # Financial files
    for year in ["fy23", "fy24", "fy25"]:
        paths["financials"][year] = structured_dir / company_name / f"{year}.json"
    
    # Text section files
    for year in ["FY23", "FY24", "FY25"]:
        paths["text_sections"][f"{year}_corporate_overview"] = text_sections_dir / company_name / f"{year}_corporate_overview.txt"
        paths["text_sections"][f"{year}_operational_mda"] = text_sections_dir / company_name / f"{year}_operational_mda.txt"
    
    return paths


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format
    
    Args:
        size_bytes: Size in bytes
    
    Returns:
        Formatted string (e.g., "1.5 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    
    return f"{size_bytes:.1f} TB"


def get_directory_size(directory: Path) -> int:
    """
    Get total size of all files in directory (recursive)
    
    Args:
        directory: Directory path
    
    Returns:
        Total size in bytes
    """
    total = 0
    for file_path in Path(directory).rglob("*"):
        if file_path.is_file():
            total += file_path.stat().st_size
    
    return total


def create_output_filename(
    company_name: str,
    output_type: str,
    extension: str = ".json",
    include_timestamp: bool = False
) -> str:
    """
    Create standardized output filename
    
    Args:
        company_name: Company name
        output_type: Type (e.g., "tier_analysis", "validation_report")
        extension: File extension (default ".json")
        include_timestamp: If True, add timestamp
    
    Returns:
        Filename string
    """
    filename = f"{company_name}_{output_type}"
    
    if include_timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename += f"_{timestamp}"
    
    filename += extension
    
    return filename


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

if __name__ == "__main__":
    print("File Helpers - Testing")
    print("=" * 70)
    
    # Test directory creation
    test_dir = Path("/tmp/test_file_helpers")
    ensure_directory(test_dir)
    print(f"✓ Created directory: {test_dir}")
    
    # Test JSON write/read
    test_data = {"company": "Asian Paints", "tier": 1}
    test_file = test_dir / "test.json"
    
    if safe_write_json(test_data, test_file):
        print(f"✓ Wrote JSON: {test_file}")
    
    read_data = safe_read_json(test_file)
    if read_data == test_data:
        print(f"✓ Read JSON correctly")
    
    # Test file discovery
    print(f"\nFile size: {format_file_size(get_file_size(test_file))}")
    
    # Cleanup
    import shutil
    shutil.rmtree(test_dir)
    print(f"\n✓ Cleaned up test directory")
