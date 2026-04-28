import os

# 定义要检查的文件夹路径和目标文件名
folder_path = r"G:\OINet\Segmentation\postprocessing"
target_file = "morphology_processor.py"

print("=" * 40)
print(f"正在检查文件夹: {folder_path}")
print("=" * 40)

# 1. 检查文件夹是否存在
if not os.path.exists(folder_path):
    print("\n❌ 严重错误: 连文件夹都没找到！")
    print("请检查 G 盘下是否有这个路径。")
else:
    # 2. 列出文件夹下所有内容
    files_in_dir = os.listdir(folder_path)
    print("\n文件夹内的实际内容如下 (请注意看有没有拼写错误):")
    for item in files_in_dir:
        # 如果是文件，顺便打印出它的精确长度，排查隐藏空格
        if os.path.isfile(os.path.join(folder_path, item)):
            print(f" - '{item}' (字符长度: {len(item)})")
        else:
            print(f" - [{item}] (这是一个文件夹)")

    print("\n" + "=" * 40)
    print("诊断结论:")

    # 3. 判断目标文件是否存在
    if target_file in files_in_dir:
        print(f"✅ 找到了 '{target_file}'！名字和后缀完全正确。")
        print("\n💡 进一步排查方向:")
        print("既然文件确实存在，那 100% 是【循环导入】或【环境变量/路径】的问题。")
        print(
            "请尝试打开 morphology_processor.py，把里面所有的 import 语句暂时注释掉（前面加 #），然后再运行你的 smoke_test_pipeline.py 看看。")
    else:
        print(f"❌ 找不到 '{target_file}'！")
        print("\n💡 进一步排查方向:")
        print(
            "请仔细对比上面列出的文件名。是不是名字拼错了？是不是变成了 .py.txt？如果列表里根本没有类似的文件，说明文件确实丢失了，你需要找回并放入该文件夹。")