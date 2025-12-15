import sys
import argparse
import logging

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)

def main():
    parser = argparse.ArgumentParser(description="End-to-End RAG Project Manager")
    parser.add_argument('mode', choices=['ingest', 'eval', 'ui'], help="Mode to run the project in")
    
    args = parser.parse_args()
    
    if args.mode == 'ingest':
        from ingestion import load_and_index_data
        load_and_index_data()
        
    elif args.mode == 'eval':
        from evaluation import run_evaluation
        run_evaluation()
        
    elif args.mode == 'ui':
        # We assume ingestion is done
        from app import ui
        ui.launch()

if __name__ == "__main__":
    main()
