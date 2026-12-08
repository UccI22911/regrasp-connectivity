import subprocess
import os
import sys
import argparse
import time
import psutil  # 需要先 pip install psutil
import re
import random
import glob

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FEASIBLE_SCRIPT = os.path.join(SCRIPT_DIR, "feasible_grasp_data_collection.py")

SUFFIX_TO_ENV = {
    "robotiq85": "nova2_roboti85_regrasp_env",
    "robotiq140": "nova2_roboti140_regrasp_env",
    "suction_005": "nova2_suction_005_regrasp_env",
    "suction_big": "nova2_suction_big_regrasp_env",
    "suction_small": "nova2_suction_small_regrasp_env",
    "wrs3gripper": "nova2_wrsv3gripper_regrasp_env",
}


def infer_suffix(grasp_data_perfix):
    for suffix in ("suction_005", "suction_big", "suction_small", "robotiq140", "robotiq85", "wrs3gripper"):
        if suffix in grasp_data_perfix:
            return suffix
    return None


def discover_configs(base_path, mesh_base_path):
    """根据 data 目录里已有的候选 grasp pickle 自动发现配置。"""
    mesh_names = {os.path.splitext(name)[0] for name in os.listdir(mesh_base_path) if name.endswith(".stl")}
    configs = []
    skipped = []

    for path in sorted(glob.glob(os.path.join(base_path, "*.pickle"))):
        filename = os.path.basename(path)
        if filename.startswith("feasible_"):
            continue

        match = re.match(r"^(.+)_\d+\.pickle$", filename)
        if match is None:
            skipped.append((filename, "unexpected filename"))
            continue

        grasp_data_perfix = match.group(1)
        obj = None
        for mesh_name in sorted(mesh_names, key=len, reverse=True):
            if grasp_data_perfix.startswith(mesh_name + "_"):
                obj = mesh_name
                break
        if obj is None:
            skipped.append((filename, "no matching mesh"))
            continue

        suffix = infer_suffix(grasp_data_perfix)
        if suffix is None:
            skipped.append((filename, "unknown gripper suffix"))
            continue

        object_mesh_path = os.path.join(mesh_base_path, f"{obj}.stl")
        if not os.path.exists(object_mesh_path):
            skipped.append((filename, "missing mesh"))
            continue

        configs.append({
            "object": obj,
            "suffix": suffix,
            "grasp_data_perfix": grasp_data_perfix,
            "save_perfix": f"feasible_{obj}_{suffix}",
            "object_mesh_path": object_mesh_path,
            "robot_env_type": SUFFIX_TO_ENV[suffix],
            "grasp_file": filename,
        })

    return configs, skipped

def run_feasible_grasp_data_collection(base_path, save_path, grasp_data_perfix, save_perfix, object_mesh_path,
                                       robot_env_type, total_iterations=int(1e4), save_batch_size=1000,
                                       max_grasps=200, run_seed=None):
    """运行可行抓取数据收集程序"""
    script_path = FEASIBLE_SCRIPT
    
    print(f"处理配置: {grasp_data_perfix}")
    
    # 清理之前的同名进程 - 但要避免杀死当前脚本自己
    # 注释掉这个清理逻辑，因为它可能会误杀新启动的进程
    # try:
    #     os.system(f'pkill -f "{script_name}"')
    #     time.sleep(1)
    # except Exception as e:
    #     print(f"清理进程警告: {e}")
    
    # 构建命令参数 - 使用当前Python解释器
    python_executable = sys.executable  # 获取当前Python解释器路径
    
    cmd_args = [
        python_executable, script_path,
        '--total_iterations', str(total_iterations),
        '--save_batch_size', str(save_batch_size),
        '--base_path', base_path,
        '--save_path', save_path,
        '--grasp_data_perfix', grasp_data_perfix,
        '--save_perfix', save_perfix,
        '--object_mesh_path', object_mesh_path,
        '--robot_env_type', robot_env_type,
        '--max_grasps', str(max_grasps),
        '--seed', str(run_seed if run_seed is not None else random.randint(1000, 9999))
    ]
    
    # 执行进程 - 不重定向输出，让子进程直接输出到终端
    process = subprocess.Popen(
        cmd_args,
        stdout=None,  # 继承父进程的stdout
        stderr=None,  # 继承父进程的stderr
        bufsize=1,    # 行缓冲
        universal_newlines=True
    )
    
    # 设置优先级
    try:
        p = psutil.Process(process.pid)
        p.nice(-10)
    except Exception as e:
        print(f"设置优先级警告: {e}")
    
    # 等待完成
    return_code = process.wait()
    
    # 检查返回码
    if return_code != 0:
        print(f"⚠️  子进程异常退出，返回码: {return_code}")
    
    # 温和地清理进程 - 只清理当前进程，不使用 pkill
    try:
        if process.poll() is None:  # 如果进程还在运行
            process.terminate()  # 先尝试温和终止
            time.sleep(5)
            if process.poll() is None:  # 如果还没终止
                process.kill()  # 强制终止
        time.sleep(5)
    except:
        pass

def is_config_done(save_path, save_perfix, expected_samples):
    output_file = os.path.join(save_path, f"{save_perfix}.pickle")
    if not os.path.exists(output_file):
        return False
    import pickle
    with open(output_file, "rb") as f:
        n = len(pickle.load(f))
    return n >= expected_samples


def parse_args():
    parser = argparse.ArgumentParser(description='运行可行抓取数据收集')
    parser.add_argument('--runs', type=int, default=20,  help='运行次数')
    parser.add_argument('--total_iterations', type=int, default=int(1e3), help='每次运行的总迭代次数')
    parser.add_argument('--save_batch_size', type=int, default=1000, help='每批保存的数据大小')
    parser.add_argument('--max_grasps', type=int, default=200, help='使用的候选抓取数量上限')
    parser.add_argument('--skip_existing', action='store_true',
                        help='跳过已有足够样本数的配置')
    parser.add_argument('--objects', type=str, default=None,
                        help='只运行指定物体，逗号分隔，如 chips_can,power_drill')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    
    # 检查系统资源
    import psutil
    mem = psutil.virtual_memory()
    print(f"💾 系统内存: 总共 {mem.total/1024/1024/1024:.1f} GB, 可用 {mem.available/1024/1024/1024:.1f} GB")
    if mem.available < 2 * 1024 * 1024 * 1024:  # 小于2GB
        print("⚠️  可用内存不足，建议释放内存后再运行")
        import sys
        sys.exit(1)
    
    base_path = os.path.join(SCRIPT_DIR, "data")
    save_path = os.path.join(SCRIPT_DIR, "feasible_grasp")
    mesh_base_path = os.path.join(SCRIPT_DIR, "..", "mesh")
    os.makedirs(save_path, exist_ok=True)

    all_configs, skipped = discover_configs(base_path, mesh_base_path)
    if skipped:
        print("⚠️  跳过以下 grasp 文件:")
        for filename, reason in skipped:
            print(f"   • {filename}: {reason}")
    if not all_configs:
        print("❌ 未找到可运行的 grasp 配置，请先准备候选 grasp pickle 和 mesh。")
        sys.exit(1)

    if args.objects:
        selected = {name.strip() for name in args.objects.split(",") if name.strip()}
        all_configs = [c for c in all_configs if c["object"] in selected]
        if not all_configs:
            print(f"❌ --objects 未匹配到任何配置: {sorted(selected)}")
            sys.exit(1)

    expected_samples = args.runs * args.total_iterations
    if args.skip_existing:
        pending_configs = []
        for config in all_configs:
            if is_config_done(save_path, config["save_perfix"], expected_samples):
                output_file = os.path.join(save_path, f"{config['save_perfix']}.pickle")
                print(f"⏭️  已完成，跳过: {output_file}")
            else:
                pending_configs.append(config)
        all_configs = pending_configs
        if not all_configs:
            print("✅ 所有配置均已收集完毕，无需运行。")
            sys.exit(0)

    print("📋 将运行以下配置:")
    for config in all_configs:
        print(f"   • {config['grasp_file']} -> {save_path}/{config['save_perfix']}.pickle")
    
    # 设置主随机种子
    main_seed = int(time.time()) % 100000
    random.seed(main_seed)
    print(f"🎲 主随机种子: {main_seed}")
    print(f"📦 总配置数: {len(all_configs)}")
    print(f"🔄 每个配置运行次数: {args.runs}")
    print(f"📊 总运行次数: {len(all_configs) * args.runs}")
    
    # 遍历所有配置
    total_runs = len(all_configs) * args.runs
    current_run = 0
    
    for config_idx, config in enumerate(all_configs):
        print(f"\n{'='*80}")
        print(f"📦 配置 [{config_idx+1}/{len(all_configs)}]: {config['object']} - {config['suffix']}")
        print(f"{'='*80}")
        
        for i in range(args.runs):
            current_run += 1
            
            # 为每次运行生成唯一的种子
            run_seed = random.randint(1000, 9999)
            
            print(f"\n{'='*60}")
            print(f"🚀 运行 [{current_run}/{total_runs}]")
            print(f"📋 当前配置:")
            print(f"   • 物体: {config['object']}")
            print(f"   • 后缀: {config['suffix']}")
            print(f"   • 机器人环境: {config['robot_env_type']}")
            print(f"   • 抓取数据前缀: {config['grasp_data_perfix']}")
            print(f"   • 保存前缀: {config['save_perfix']}")
            print(f"   • 迭代次数: {args.total_iterations:,}")
            print(f"   • 批量大小: {args.save_batch_size}")
            print(f"   • 运行种子: {run_seed}")
            print(f"{'='*60}")  

            start_time = time.time()
            run_feasible_grasp_data_collection(
                base_path=base_path,
                save_path=save_path,
                grasp_data_perfix=config['grasp_data_perfix'],
                save_perfix=config['save_perfix'],
                object_mesh_path=config['object_mesh_path'],
                robot_env_type=config['robot_env_type'],
                total_iterations=args.total_iterations,
                save_batch_size=args.save_batch_size,
                max_grasps=args.max_grasps,
                run_seed=run_seed
            )
            end_time = time.time()
            duration = end_time - start_time
            
            print(f"\n{'='*60}")
            print(f"✅ 运行 [{current_run}/{total_runs}] 完成")
            print(f"⏱️  耗时: {duration:.2f}秒 ({duration/60:.2f}分钟)")
            print(f"📊 总进度: {(current_run/total_runs)*100:.1f}% ({current_run}/{total_runs})")
            print(f"🔄 剩余运行: {total_runs-current_run}")
            print(f"📈 预计剩余时间: {(total_runs-current_run) * duration / 60:.1f} 分钟")
            
            # 检查内存并等待
            mem = psutil.virtual_memory()
            print(f"💾 当前可用内存: {mem.available/1024/1024/1024:.1f} GB")
            if mem.available < 1.5 * 1024 * 1024 * 1024:  # 小于1.5GB
                print("⚠️  内存不足，等待10秒...")
                time.sleep(10)
            else:
                time.sleep(2)  # 正常情况等待2秒
            print(f"{'='*60}\n")

