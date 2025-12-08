"""
对话式 P&ID Agent 使用演示
展示如何通过代码调用 Agent
"""
from pid_agent import PIDAgent

def demo_basic_chat():
    """演示：基本对话"""
    print("=" * 60)
    print("演示 1: 基本对话")
    print("=" * 60)
    
    # 初始化 Agent
    agent = PIDAgent(
        api_key="your-api-key-here",
        base_url="https://api.openai.com/v1"
    )
    
    # 创建会话
    session_id = "demo_session_1"
    
    # 用户询问
    print("\n用户: 你好，你能做什么？")
    response = agent.chat(session_id, "你好，你能做什么？")
    print(f"\nAI: {response['message']}")

def demo_with_image():
    """演示：上传图片并分析"""
    print("\n" + "=" * 60)
    print("演示 2: 图片分析")
    print("=" * 60)
    
    agent = PIDAgent(
        api_key="your-api-key-here",
        base_url="https://api.openai.com/v1"
    )
    
    session_id = "demo_session_2"
    
    # 假设有图片路径
    image_path = "results/test_task/pid_image.png"
    
    print(f"\n用户: [上传图片] 请分析这张 P&ID 图")
    response = agent.chat(
        session_id, 
        "请详细分析这张 P&ID 图，包括设备、管道和工艺流程",
        image_path=image_path
    )
    
    print(f"\nAI: {response['message']}")
    
    # 查看调用了哪些工具
    if response.get('tool_calls'):
        print("\n使用的工具:")
        for tool_call in response['tool_calls']:
            print(f"  - {tool_call['tool']}")

def demo_multi_turn():
    """演示：多轮对话"""
    print("\n" + "=" * 60)
    print("演示 3: 多轮对话")
    print("=" * 60)
    
    agent = PIDAgent(
        api_key="your-api-key-here",
        base_url="https://api.openai.com/v1"
    )
    
    session_id = "demo_session_3"
    image_path = "results/test_task/pid_image.png"
    
    # 第一轮：上传并分析
    print("\n用户: [上传图片] 这张图有哪些设备？")
    response1 = agent.chat(session_id, "这张图有哪些设备？", image_path)
    print(f"\nAI: {response1['message'][:200]}...")
    
    # 第二轮：追问细节（AI 会记住之前的对话）
    print("\n用户: E-101 的参数是多少？")
    response2 = agent.chat(session_id, "E-101 的参数是多少？")
    print(f"\nAI: {response2['message']}")
    
    # 第三轮：要求对比
    print("\n用户: 能用快速方法重新分析吗？")
    response3 = agent.chat(session_id, "能用快速方法重新分析并对比结果吗？", image_path)
    print(f"\nAI: {response3['message'][:200]}...")

def demo_tool_selection():
    """演示：AI 自动选择工具"""
    print("\n" + "=" * 60)
    print("演示 4: AI 智能选择工具")
    print("=" * 60)
    
    agent = PIDAgent(
        api_key="your-api-key-here",
        base_url="https://api.openai.com/v1"
    )
    
    image_path = "results/test_task/pid_image.png"
    
    # 不同的提问方式，AI 会选择不同的工具
    
    # 情况1：要求快速分析
    print("\n--- 情况 1: 快速分析 ---")
    response1 = agent.chat("session_4a", "快速看一下这张图有什么", image_path)
    print(f"AI 可能使用: CV Pipeline (快速)")
    
    # 情况2：要求详细分析
    print("\n--- 情况 2: 详细分析 ---")
    response2 = agent.chat("session_4b", "详细分析这张复杂图纸", image_path)
    print(f"AI 可能使用: Enhanced Mode (精确)")
    
    # 情况3：只是问问题
    print("\n--- 情况 3: 简单提问 ---")
    response3 = agent.chat("session_4c", "P&ID 图通常包含哪些元素？")
    print(f"AI 可能: 不使用工具，直接回答")

def main():
    """主函数"""
    print("🤖 P&ID Agent 使用演示")
    print("=" * 60)
    print("\n本演示展示如何通过代码调用对话式 Agent")
    print("注意：需要先配置有效的 API Key")
    print("\n运行 Web 版本：python app_chat.py")
    print("=" * 60)
    
    # 运行各个演示（需要有效的 API Key）
    # demo_basic_chat()
    # demo_with_image()
    # demo_multi_turn()
    # demo_tool_selection()
    
    print("\n💡 提示：")
    print("1. 替换 'your-api-key-here' 为真实的 API Key")
    print("2. 确保图片路径正确")
    print("3. 取消注释上面的演示函数来运行")
    print("\n推荐使用 Web 界面获得更好的体验！")
    print("启动命令: bash start_chat.sh")

if __name__ == "__main__":
    main()
