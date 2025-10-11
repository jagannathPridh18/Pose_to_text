import os
import re

def clean_filename(filename):
    """Replace all special characters with underscores in filename"""
    # Split filename and extension
    name, ext = os.path.splitext(filename)
    
    # Replace all special characters with underscores
    # Keep only alphanumeric characters and replace everything else with _
    clean_name = re.sub(r'[^a-zA-Z0-9]+', '_', name)
    
    # Remove leading/trailing underscores
    clean_name = clean_name.strip('_')
    
    # Reconstruct filename with extension
    clean_filename = clean_name + ext
    
    return clean_filename

def rename_files_in_folder(folder_path, file_extension=None):
    """Rename all files in a folder by cleaning their names"""
    if not os.path.exists(folder_path):
        print(f"✗ Folder not found: {folder_path}")
        return
    
    renamed_count = 0
    skipped_count = 0
    
    print(f"\n📁 Processing folder: {folder_path}")
    print("=" * 60)
    
    # Get all files in the folder
    files = os.listdir(folder_path)
    
    for filename in files:
        # Filter by extension if specified
        if file_extension and not filename.endswith(file_extension):
            continue
        
        old_path = os.path.join(folder_path, filename)
        
        # Skip if it's a directory
        if os.path.isdir(old_path):
            continue
        
        # Clean the filename
        new_filename = clean_filename(filename)
        new_path = os.path.join(folder_path, new_filename)
        
        # Rename only if the name changed
        if old_path != new_path:
            # Check if target filename already exists
            if os.path.exists(new_path):
                print(f"⚠️  Skipped (target exists): {filename}")
                skipped_count += 1
            else:
                os.rename(old_path, new_path)
                print(f"✓ Renamed: {filename}")
                print(f"       → {new_filename}")
                renamed_count += 1
        else:
            skipped_count += 1
    
    print(f"\n📊 Summary: {renamed_count} renamed, {skipped_count} skipped")

# Main execution
if __name__ == "__main__":
    # Specify your folder paths
    videos_folder = "./videos_new"  # Change to your videos folder path
    transcripts_folder = "./transcripts_new"  # Change to your transcripts folder path
    
    print("🚀 Starting file renaming process...")
    
    # Rename video files (.mp4)
    rename_files_in_folder(videos_folder, file_extension=".mp4")
    
    # Rename transcript files (.txt)
    rename_files_in_folder(transcripts_folder, file_extension=".txt")
    
    print("\n✅ File renaming completed!")