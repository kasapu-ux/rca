import os
import json
import shutil
from pathlib import Path
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class DataProcessor:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        self.input_dir = self.data_dir / "input"
        self.output_dir = self.data_dir / "output"
        self.input_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)

    def setup_data_structure(self):
        """Create the data directory structure"""
        structure = {
            "data/": "Main data directory",
            "data/input/": "Place your PDF and STEP files here",
            "data/output/": "Processed JSON outputs will be saved here",
            "data/input/README.txt": "Instructions for file placement"
        }
        
        # Create README file
        readme_content = """
# Data Directory Structure

## Input Files
Place your files in the `data/input/` directory:

1. **PDF Files**: Technical drawings (e.g., A332160001_B.pdf)
2. **STEP Files**: 3D CAD files (e.g., 332160.STEP)

## Supported Formats
- PDF: 2D technical drawings
- STEP: 3D CAD files

## Output Files
Processed JSON files will be saved in `data/output/` directory with timestamp.

## Example Files
Based on your teammate's output, you should have:
- A332160001_B.pdf
- 332160.STEP

Place these files in the `data/input/` directory before running the processor.
        """
        
        readme_path = self.input_dir / "README.txt"
        with open(readme_path, 'w') as f:
            f.write(readme_content)
        
        logger.info("Data directory structure created successfully")
        return structure

    def validate_input_files(self) -> Dict[str, Any]:
        """Validate input files and return status"""
        validation_result = {
            "valid": True,
            "files_found": [],
            "missing_files": [],
            "errors": []
        }
        
        # Check for common file extensions
        pdf_files = list(self.input_dir.glob("*.pdf"))
        step_files = list(self.input_dir.glob("*.step")) + list(self.input_dir.glob("*.STEP"))
        
        if pdf_files:
            validation_result["files_found"].extend([str(f) for f in pdf_files])
        else:
            validation_result["missing_files"].append("PDF file")
            validation_result["valid"] = False
        
        if step_files:
            validation_result["files_found"].extend([str(f) for f in step_files])
        else:
            validation_result["missing_files"].append("STEP file")
            validation_result["valid"] = False
        
        # Check file sizes
        for file_path in pdf_files + step_files:
            try:
                size_mb = file_path.stat().st_size / (1024 * 1024)
                if size_mb > 100:  # 100MB limit
                    validation_result["errors"].append(f"File {file_path.name} is too large ({size_mb:.1f}MB)")
            except Exception as e:
                validation_result["errors"].append(f"Error checking {file_path.name}: {str(e)}")
        
        return validation_result

    def get_input_files(self) -> Dict[str, str]:
        """Get input file paths"""
        pdf_files = list(self.input_dir.glob("*.pdf"))
        step_files = list(self.input_dir.glob("*.step")) + list(self.input_dir.glob("*.STEP"))
        
        result = {}
        
        if pdf_files:
            result["pdf"] = str(pdf_files[0])  # Take first PDF
        if step_files:
            result["step"] = str(step_files[0])  # Take first STEP
        
        return result

    def save_output(self, output_data: Dict[str, Any], filename: str = None) -> str:
        """Save output data to JSON file"""
        if filename is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"workflow2_output_{timestamp}.json"
        
        output_path = self.output_dir / filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Output saved to: {output_path}")
        return str(output_path)

    def list_outputs(self) -> List[Dict[str, Any]]:
        """List all output files with metadata"""
        outputs = []
        
        for output_file in self.output_dir.glob("*.json"):
            try:
                stat = output_file.stat()
                outputs.append({
                    "filename": output_file.name,
                    "path": str(output_file),
                    "size_mb": stat.st_size / (1024 * 1024),
                    "created": stat.st_ctime
                })
            except Exception as e:
                logger.error(f"Error reading {output_file}: {e}")
        
        # Sort by creation time (newest first)
        outputs.sort(key=lambda x: x["created"], reverse=True)
        return outputs

    def cleanup_old_outputs(self, keep_last: int = 5):
        """Clean up old output files, keeping only the most recent ones"""
        outputs = self.list_outputs()
        
        if len(outputs) > keep_last:
            files_to_delete = outputs[keep_last:]
            for file_info in files_to_delete:
                try:
                    Path(file_info["path"]).unlink()
                    logger.info(f"Deleted old output: {file_info['filename']}")
                except Exception as e:
                    logger.error(f"Error deleting {file_info['filename']}: {e}")

    def copy_sample_files(self, source_pdf: str = None, source_step: str = None):
        """Copy sample files to input directory (if provided)"""
        if source_pdf and os.path.exists(source_pdf):
            dest_pdf = self.input_dir / Path(source_pdf).name
            shutil.copy2(source_pdf, dest_pdf)
            logger.info(f"Copied PDF file: {dest_pdf}")
        
        if source_step and os.path.exists(source_step):
            dest_step = self.input_dir / Path(source_step).name
            shutil.copy2(source_step, dest_step)
            logger.info(f"Copied STEP file: {dest_step}")

# Example usage
def main():
    processor = DataProcessor()
    
    # Setup data structure
    processor.setup_data_structure()
    
    # Validate input files
    validation = processor.validate_input_files()
    print("File Validation Results:")
    print(json.dumps(validation, indent=2))
    
    if validation["valid"]:
        input_files = processor.get_input_files()
        print(f"\nInput files found: {input_files}")
    else:
        print("\nPlease place your PDF and STEP files in the data/input/ directory")

if __name__ == "__main__":
    main()
