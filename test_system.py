"""
系统测试脚本 - 验证各个模块是否正常工作
"""

def test_imports():
    """测试所有模块是否可以正常导入"""
    print("🔍 Testing module imports...")
    
    try:
        from vision_engine import VisionEngine
        print("✅ VisionEngine imported successfully")
    except Exception as e:
        print(f"❌ VisionEngine import failed: {e}")
        return False
    
    try:
        from ocr_engine import OCREngine
        print("✅ OCREngine imported successfully")
    except Exception as e:
        print(f"❌ OCREngine import failed: {e}")
        return False
    
    try:
        from topology_solver import TopologySolver
        print("✅ TopologySolver imported successfully")
    except Exception as e:
        print(f"❌ TopologySolver import failed: {e}")
        return False
    
    try:
        from data_fusion import DataFusion
        print("✅ DataFusion imported successfully")
    except Exception as e:
        print(f"❌ DataFusion import failed: {e}")
        return False
    
    try:
        from llm_referee import LLMReferee
        print("✅ LLMReferee imported successfully")
    except Exception as e:
        print(f"❌ LLMReferee import failed: {e}")
        return False
    
    return True

def test_initialization():
    """测试模块初始化"""
    print("\n🔧 Testing module initialization...")
    
    try:
        from vision_engine import VisionEngine
        vision_engine = VisionEngine(yolov8_model_path=None)
        print("✅ VisionEngine initialized")
    except Exception as e:
        print(f"❌ VisionEngine initialization failed: {e}")
        return False
    
    try:
        from ocr_engine import OCREngine
        ocr_engine = OCREngine(use_gpu=False)
        print("✅ OCREngine initialized")
    except Exception as e:
        print(f"❌ OCREngine initialization failed: {e}")
        return False
    
    try:
        from topology_solver import TopologySolver
        topology_solver = TopologySolver()
        print("✅ TopologySolver initialized")
    except Exception as e:
        print(f"❌ TopologySolver initialization failed: {e}")
        return False
    
    try:
        from data_fusion import DataFusion
        data_fusion = DataFusion()
        print("✅ DataFusion initialized")
    except Exception as e:
        print(f"❌ DataFusion initialization failed: {e}")
        return False
    
    try:
        from llm_referee import LLMReferee
        llm_referee = LLMReferee(
            api_key="test_key",
            base_url="https://api.openai.com/v1"
        )
        print("✅ LLMReferee initialized")
    except Exception as e:
        print(f"❌ LLMReferee initialization failed: {e}")
        return False
    
    return True

def test_dependencies():
    """测试关键依赖是否安装"""
    print("\n📦 Testing dependencies...")
    
    dependencies = [
        ("flask", "Flask"),
        ("cv2", "OpenCV"),
        ("numpy", "NumPy"),
        ("PIL", "Pillow"),
        ("openai", "OpenAI"),
    ]
    
    all_ok = True
    for module_name, display_name in dependencies:
        try:
            __import__(module_name)
            print(f"✅ {display_name} installed")
        except ImportError:
            print(f"❌ {display_name} not installed")
            all_ok = False
    
    # 可选依赖
    optional_deps = [
        ("easyocr", "EasyOCR"),
        ("pytesseract", "Tesseract"),
        ("ultralytics", "Ultralytics (YOLO)"),
    ]
    
    print("\n📦 Testing optional dependencies...")
    for module_name, display_name in optional_deps:
        try:
            __import__(module_name)
            print(f"✅ {display_name} installed")
        except ImportError:
            print(f"⚠️  {display_name} not installed (optional)")
    
    return all_ok

def main():
    print("=" * 60)
    print("🧪 P&ID Recognition System - Component Test")
    print("=" * 60)
    
    # 测试依赖
    deps_ok = test_dependencies()
    
    # 测试导入
    imports_ok = test_imports()
    
    # 测试初始化
    init_ok = test_initialization()
    
    print("\n" + "=" * 60)
    if deps_ok and imports_ok and init_ok:
        print("✅ All tests passed! System is ready.")
        print("\n💡 Next steps:")
        print("   1. Configure API key in app.py or config.py")
        print("   2. Run: python app.py")
        print("   3. Open: http://localhost:5000")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("\n💡 Suggestions:")
        print("   1. Install missing dependencies: pip install -r requirements.txt")
        print("   2. Check Python version (3.8+ recommended)")
    print("=" * 60)

if __name__ == "__main__":
    main()
