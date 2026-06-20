"""
IntelliCar Valuation System Master Control Panel
Main Entry Orchestration Point
"""

import os
import subprocess
import sys

def main():
    print("="*75)
    print("🚗 INTELLICAR VALUATION SYSTEM: COMMAND PANEL")
    print("     Production Pipeline Orchestration and Framework Core")
    print("="*75)
    print()

    print("Available Commands:")
    print(" [1] Preprocess Data     → (Runs data pipeline & cleans records)")
    print(" [2] Train Models        → (Fits algorithms & serializes champion model)")
    print(" [3] Run Streamlit App   → (Launches local browser dashboard interface)")
    print(" [4] Full Pipeline Run   → (Sequentially cleans, trains, and launches app)")
    print()

    choice = input("Enter your choice (1-4) or press Enter to run Streamlit: ").strip()

    if choice == "1":
        print("\n🔄 Running Data Preprocessing Layer Routine...")
        subprocess.run([sys.executable, "src/data_preprocessing.py"])

    elif choice == "2":
        print("\n🔄 Running Machine Learning Training Algorithms Loop...")
        subprocess.run([sys.executable, "src/model_training.py"])

    elif choice == "4":
        print("\n🔄 Running Full Sequential Pipeline Lifecycle...")
        subprocess.run([sys.executable, "src/data_preprocessing.py"])
        subprocess.run([sys.executable, "src/model_training.py"])
        print("\n✅ Pipeline complete. Passing control threads to Streamlit app UI...")
        start_streamlit()

    else:
        print("\n🚀 Starting Streamlit UI App Thread...")
        start_streamlit()


def start_streamlit():
    """Launch the clean Streamlit app process neatly"""
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py"], check=True)
    except KeyboardInterrupt:
        print("\n👋 IntelliCar UI threads safely disconnected.")
    except Exception as e:
        print(f"\n❌ Error launching Streamlit context thread engine: {e}")
        print("Please resolve manually in prompt shell running: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()