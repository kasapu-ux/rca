#!/usr/bin/env python3
"""
Main execution script for Workflow 2 Technical Drawing Processor
"""

import os
import sys
import json
import logging
from pathlib import Path
from dotenv import load_dotenv

from workflow2_processor import Workflow2Processor
from data_processor import DataProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def check_environment():
    """Check if required environment variables are set"""
    load_dotenv()
    
    required_vars = ["GEMINI_API_KEY"]
    missing_vars = []
    
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {missing_vars}")
        logger.error("Please create a .env file with the required variables")
        logger.error("See env_example.txt for reference")
        return False
    
    return True

def main():
    """Main execution function"""
    logger.info("Starting Workflow 2 Technical Drawing Processor")
    
    # Check environment
    if not check_environment():
        sys.exit(1)
    
    # Initialize processors
    data_processor = DataProcessor()
    workflow_processor = Workflow2Processor()
    
    # Setup data structure
    data_processor.setup_data_structure()
    
    # Validate input files
    logger.info("Validating input files...")
    validation = data_processor.validate_input_files()
    
    if not validation["valid"]:
        logger.error("Input validation failed:")
        logger.error(f"Missing files: {validation['missing_files']}")
        logger.error(f"Errors: {validation['errors']}")
        logger.error("\nPlease place your PDF and STEP files in the data/input/ directory")
        sys.exit(1)
    
    # Get input files
    input_files = data_processor.get_input_files()
    logger.info(f"Processing files: {input_files}")
    
    if "pdf" not in input_files or "step" not in input_files:
        logger.error("Both PDF and STEP files are required")
        sys.exit(1)
    
    try:
        # Process files using Workflow 2
        logger.info("Starting Workflow 2 processing...")
        result = workflow_processor.process_files(
            input_files["pdf"], 
            input_files["step"]
        )
        
        # Save output
        output_file = data_processor.save_output(result)
        
        # Display results
        if result["success"]:
            logger.info("Processing completed successfully!")
            logger.info(f"Output saved to: {output_file}")
            
            # Display summary
            summary = result["summary"]
            logger.info(f"Part Number: {summary['part_info']['part_number']}")
            logger.info(f"Description: {summary['part_info']['description']}")
            logger.info(f"Material: {summary['material_and_finish']['material']}")
            
            features = summary["features"]
            logger.info(f"Holes found: {len(features['holes'])}")
            logger.info(f"Chamfers found: {len(features['chamfers'])}")
            logger.info(f"Threads found: {len(features['threads'])}")
            
            if "confidence_scores" in result and result["confidence_scores"]:
                avg_confidence = sum(result["confidence_scores"].values()) / len(result["confidence_scores"])
                logger.info(f"Average confidence: {avg_confidence:.2f}")
            else:
                logger.info("No confidence scores available")
            
            logger.info(f"Processing time: {result['processing_time']:.2f} seconds")
            
        else:
            logger.error(f"Processing failed: {result['error_message']}")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Unexpected error during processing: {str(e)}")
        sys.exit(1)

def process_single_files(pdf_path: str, step_path: str, output_dir: str = "data/output"):
    """Process single files directly (alternative entry point)"""
    if not check_environment():
        return None
    
    if not os.path.exists(pdf_path):
        logger.error(f"PDF file not found: {pdf_path}")
        return None
    
    if not os.path.exists(step_path):
        logger.error(f"STEP file not found: {step_path}")
        return None
    
    # Initialize processor
    workflow_processor = Workflow2Processor()
    
    try:
        # Process files
        result = workflow_processor.process_files(pdf_path, step_path)
        
        # Save output
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        output_file = output_path / f"workflow2_output_{os.path.basename(pdf_path)}.json"
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        logger.info(f"Output saved to: {output_file}")
        return str(output_file)
        
    except Exception as e:
        logger.error(f"Error processing files: {str(e)}")
        return None

if __name__ == "__main__":
    if len(sys.argv) == 3:
        # Direct file processing mode
        pdf_path = sys.argv[1]
        step_path = sys.argv[2]
        result = process_single_files(pdf_path, step_path)
        if result:
            print(f"Processing complete. Output: {result}")
        else:
            sys.exit(1)
    else:
        # Standard mode using data directory
        main()
