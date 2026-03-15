
import sys
import os

def verify():
    print("--- Python Environment Verification ---")
    print(f"Python Executable: {sys.executable}")
    print(f"Python Version: {sys.version}")
    
    try:
        import crewai
        print(f"✅ crewai installed: {crewai.__version__} at {crewai.__file__}")
    except ImportError:
        print("❌ crewai NOT found")

    try:
        from crewai.tools import BaseTool
        print("✅ BaseTool successfully imported from crewai.tools")
    except ImportError as e:
        print(f"❌ Failed to import BaseTool from crewai.tools: {e}")

    try:
        import crewai_tools
        print(f"✅ crewai-tools installed: {crewai_tools.__version__}")
    except ImportError:
        print("❌ crewai-tools NOT found")

    print("\n--- Troubleshooting Tips ---")
    print("1. If '✅' appears above but you see red squiggles in VS Code:")
    print("   - Press Cmd+Shift+P -> 'Python: Select Interpreter'")
    print(f"   - Ensure '{sys.executable}' is selected.")
    print("2. If '❌' appears above, run:")
    print("   - pip install crewai crewai-tools")

if __name__ == "__main__":
    verify()
