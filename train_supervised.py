import os
import shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import collections
import matplotlib.pyplot as plt # 📈 新增绘图库

# ==========================================
# 1. 核心配置 (Config)
# ==========================================
SOURCE_DIR = r"D:\amassdata\motions_by_type_1(2)"  
EXPORT_DIR = r"D:\amassdata\CLEANED_OUTPUT_V2" 
STATE_FILE = "dataset_state_v2.csv"               

CLASS_NAMES = [
    'tracking_dance', 'tracking_fallandgetup', 'tracking_fight', 
    'tracking_gesture', 'tracking_ground', 'tracking_jump', 
    'tracking_obstacle', 'tracking_pose', 'tracking_push', 
    'tracking_run', 'tracking_sit', 'tracking_sprint', 
    'tracking_throw', 'tracking_treadmill', 'tracking_turn', 
    'tracking_vehicle', 'tracking_walk'
]
LABEL_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_MAP = {i: name for name, i in LABEL_MAP.items()}

# --- 训练参数 ---
MAX_ROUNDS = 20           
EPOCHS_PER_ROUND = 10     
BATCH_SIZE = 128          
SEQ_LEN = 60              
LR = 0.001

# --- 🔧 策略微调 ---
CONF_THRESHOLD_START = 0.98
CONF_THRESHOLD_END = 0.85
MARGIN_THRESHOLD = 0.05   # 🔥 新增: Top1 和 Top2 的最小差距

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# 2. 增强型模型 (Advanced Model)
# ==========================================
class AdvancedMotionNet(nn.Module):
    def __init__(self, num_classes, input_dim=72, hidden_dim=256):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, 
            batch_first=True, 
            num_layers=2, 
            dropout=0.3,
            bidirectional=False
        )
        self.ln = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        self.lstm.flatten_parameters()
        output, (hn, _) = self.lstm(x)
        feat = self.ln(hn[-1]) 
        return self.head(feat)

# ==========================================
# 3. 数据管理器 (支持权重)
# ==========================================
class DataManager:
    def __init__(self, root_dir, state_file):
        self.root_dir = root_dir
        self.state_file = state_file
        self.data_cache = {} 
        self.history = {'loss': [], 'labeled_count': [], 'entropy': []}
        
        # 0. 构建关键词映射表 (Smart Mapping)
        # 例如: 只要路径包含 "run", 就映射到 "tracking_run"
        self.keyword_map = {}
        for full_name in CLASS_NAMES:
            # 提取核心词: tracking_run -> run
            core_word = full_name.replace('tracking_', '')
            self.keyword_map[core_word] = LABEL_MAP[full_name]
            
        # 1. 初始化状态
        self.df = self._initialize_state()
        self.mean = 0
        self.std = 1
        
        # 2. 如果有数据，计算统计量
        if len(self.df) > 0:
            self._precalc_statistics()
        else:
            print("⚠️ 警告: 初始化后没有发现任何有效文件路径。")

    def _initialize_state(self):
        # 检查是否需要强制重置
        if os.path.exists(self.state_file):
            df = pd.read_csv(self.state_file)
            labeled_count = len(df[df['label'] != -1])
            if labeled_count == 0:
                print(f"♻️ 检测到 CSV ({self.state_file}) 中没有有效标签，正在强制重新扫描...")
                # 不返回，继续向下执行重新扫描
            else:
                print(f"📂 加载已有进度: {self.state_file} (已标记 {labeled_count} 个)")
                return df
        
        print(f"🔍 深度智能扫描目录: {self.root_dir}")
        records = []
        match_count = 0
        
        for root, dirs, files in os.walk(self.root_dir):
            for f in files:
                if not f.endswith('.npz'): continue
                full_path = os.path.join(root, f)
                
                # --- 🔥 核心修改: 智能模糊匹配 ---
                norm_path = full_path.replace('\\', '/').lower() # 全转小写
                
                initial_label = -1
                status = 'unlabeled'
                conf = 0.0
                
                # 遍历所有关键词: run, walk, jump...
                for keyword, label_idx in self.keyword_map.items():
                    # 检查关键词是否在路径中 (作为独立单词出现更安全，但这里先用简单包含)
                    # 加斜杠防止 'walk' 匹配到 'sidewalk'
                    if f"/{keyword}/" in norm_path or f"_{keyword}_" in norm_path or f"/{keyword}" in norm_path:
                        initial_label = label_idx
                        status = 'labeled'
                        conf = 1.0
                        match_count += 1
                        break 
                    # 备用：如果文件夹名直接就是关键词
                    if keyword in norm_path.split('/'):
                        initial_label = label_idx
                        status = 'labeled'
                        conf = 1.0
                        match_count += 1
                        break
                
                records.append({
                    'path': full_path,
                    'label': initial_label,
                    'status': status,
                    'confidence': conf,
                    'pred_round': 0
                })
        
        print(f"📝 扫描完成: 发现 {len(records)} 个文件，其中 {match_count} 个已匹配到初始标签。")
        
        if match_count == 0:
            print("\n❌ 严重警告: 依然没有匹配到任何标签！")
            print("   -> 请检查你的文件夹名字是否包含: run, walk, jump, dance 等英文单词。")
            print("   -> 你的第一个文件路径是:", records[0]['path'] if records else "无")
            
        return pd.DataFrame(records)

    def load_data_into_ram(self):
        print("💾 正在加载数据到内存...")
        valid_paths = []
        paths = self.df['path'].tolist()
        
        # 只需要加载一次
        for p in tqdm(paths):
            try:
                with np.load(p, allow_pickle=True) as data:
                    best_arr = None
                    max_len = 0
                    for k in data.files:
                        arr = data[k]
                        if not hasattr(arr, 'shape'): continue
                        if arr.ndim == 3: arr = arr.reshape(arr.shape[0], -1)
                        
                        # 宽松校验: 只要长度>10且维度>10
                        if arr.ndim == 2 and arr.shape[1] > 10:
                            if arr.shape[0] > max_len:
                                max_len = arr.shape[0]
                                best_arr = arr
                    
                    if best_arr is not None:
                        # 裁剪/填充
                        target_dim = 72
                        curr_dim = best_arr.shape[1]
                        if curr_dim > target_dim: best_arr = best_arr[:, :target_dim]
                        elif curr_dim < target_dim: 
                            padding = np.zeros((best_arr.shape[0], target_dim - curr_dim))
                            best_arr = np.hstack([best_arr, padding])
                            
                        self.data_cache[p] = best_arr.astype(np.float32)
                        valid_paths.append(p)
            except: pass
        
        self.df = self.df[self.df['path'].isin(valid_paths)].reset_index(drop=True)
        print(f"✅ 成功加载 {len(self.data_cache)} 个有效样本。")

    def _precalc_statistics(self):
        labeled_df = self.df[self.df['label'] != -1]
        if len(labeled_df) == 0: return # 没数据就不算

        labeled_paths = labeled_df['path']
        all_data = []
        sample_paths = labeled_paths.sample(min(len(labeled_paths), 500)) 
        
        for p in sample_paths:
            if p in self.data_cache: all_data.append(self.data_cache[p])
        
        if all_data:
            concat = np.concatenate(all_data, axis=0)
            self.mean = np.mean(concat, axis=0)
            self.std = np.std(concat, axis=0) + 1e-6
    
    def get_dataset(self, mode='train'):
        if mode == 'train':
            subset = self.df[self.df['label'] != -1]
        else:
            subset = self.df[self.df['label'] == -1]
        return RAMDataset(subset, self.data_cache, self.mean, self.std)

    def update_predictions(self, updates, round_idx):
        for path, info in updates.items():
            idx = self.df[self.df['path'] == path].index
            if not idx.empty:
                self.df.loc[idx, 'label'] = info['label']
                self.df.loc[idx, 'confidence'] = info['conf']
                self.df.loc[idx, 'status'] = 'auto_labeled'
                self.df.loc[idx, 'pred_round'] = round_idx
        self.df.to_csv(self.state_file, index=False)

class RAMDataset(Dataset):
    def __init__(self, df_subset, data_cache, mean, std, seq_len=SEQ_LEN):
        self.paths = df_subset['path'].tolist()
        self.labels = df_subset['label'].tolist()
        self.confs = df_subset['confidence'].tolist() # 🔥 获取置信度
        self.cache = data_cache
        self.seq_len = seq_len
        self.mean = mean
        self.std = std

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        raw_data = self.cache[path]
        
        # Crop / Pad
        length = raw_data.shape[0]
        if length > self.seq_len:
            start = np.random.randint(0, length - self.seq_len)
            clip = raw_data[start : start+self.seq_len]
        else:
            pad = np.zeros((self.seq_len - length, 72))
            clip = np.vstack([raw_data, pad])
            
        # Normalize
        clip = (clip - self.mean) / self.std
        
        # 🔥 Return Weight (confidence)
        weight = torch.tensor(self.confs[idx], dtype=torch.float32)
            
        return torch.from_numpy(clip.astype(np.float32)), self.labels[idx], weight, path

# ==========================================
# 4. 辅助工具: 绘图与导出
# ==========================================
def plot_training_curves(history, save_path="training_log.png"):
    """📈 绘制训练过程图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Loss
    ax1.plot(history['loss'], label='Train Loss', color='red')
    ax1.set_title("Training Loss per Round")
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Weighted Loss")
    ax1.grid(True)
    
    # Plot 2: Labeled Count & Entropy
    ax2.plot(history['labeled_count'], label='Total Labeled Samples', color='blue')
    ax2_right = ax2.twinx()
    ax2_right.plot(history['entropy'], label='Label Entropy', color='green', linestyle='--')
    
    ax2.set_title("Dataset Growth & Diversity")
    ax2.set_xlabel("Round")
    ax2.set_ylabel("Count")
    ax2_right.set_ylabel("Entropy")
    
    # Legends
    lines, labels = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_right.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc=0)
    
    plt.savefig(save_path)
    print(f"📊 训练曲线已保存至: {save_path}")

def export_results(manager, dest_root):
    print(f"\n📦 正在导出数据到: {dest_root}")
    if not os.path.exists(dest_root): os.makedirs(dest_root)
    valid_df = manager.df[manager.df['label'] != -1]
    
    count = 0
    for _, row in tqdm(valid_df.iterrows(), total=len(valid_df), desc="Copying"):
        src = row['path']
        label_idx = int(row['label'])
        class_name = IDX_MAP[label_idx]
        target_dir = os.path.join(dest_root, class_name)
        os.makedirs(target_dir, exist_ok=True)
        fname = os.path.basename(src)
        if row['status'] == 'auto_labeled':
            fname = f"auto_{row['confidence']:.2f}_{fname}"
        dst = os.path.join(target_dir, fname)
        try:
            shutil.copy2(src, dst)
            count += 1
        except: pass
    print(f"🎉 导出完成！共处理 {count} 个文件。")

# ==========================================
# 5. 主程序 (Main)
# ==========================================
if __name__ == "__main__":
    print(f"🚀 系统启动 | 设备: {DEVICE} | Margin: {MARGIN_THRESHOLD}")
    
    dm = DataManager(SOURCE_DIR, STATE_FILE)
    dm.load_data_into_ram()
    
    model = AdvancedMotionNet(len(CLASS_NAMES)).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    
    # 🔥 关键修改 1: reduction='none' 用于手动加权
    criterion = nn.CrossEntropyLoss(reduction='none') 
    
    for round_idx in range(MAX_ROUNDS):
        curr_threshold = CONF_THRESHOLD_START - (CONF_THRESHOLD_START - CONF_THRESHOLD_END) * (round_idx / MAX_ROUNDS)
        
        # --- A. 训练 (Training) ---
        train_ds = dm.get_dataset('train')
        if len(train_ds) == 0: break
        
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        model.train()
        
        round_losses = []
        pbar = tqdm(range(EPOCHS_PER_ROUND), leave=False, desc=f"Round {round_idx+1}")
        
        for _ in pbar:
            batch_loss = []
            for x, y, w, _ in train_loader:
                x, y, w = x.to(DEVICE), y.to(DEVICE), w.to(DEVICE)
                
                optimizer.zero_grad()
                out = model(x)
                
                # 🔥 关键修改 2: 加权 Loss
                loss_raw = criterion(out, y) # [batch_size]
                loss = (loss_raw * w).mean() # Apply weights: Human=1.0, Auto=Conf
                
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            round_losses.append(np.mean(batch_loss))
            pbar.set_postfix({'loss': f"{round_losses[-1]:.4f}"})
        
        # 记录 Loss
        dm.history['loss'].append(np.mean(round_losses))

        # --- B. 推理 (Inference) ---
        infer_ds = dm.get_dataset('unlabeled')
        if len(infer_ds) == 0: break
        
        infer_loader = DataLoader(infer_ds, batch_size=BATCH_SIZE*2, shuffle=False)
        model.eval()
        
        new_updates = {}
        moved_count = 0
        
        with torch.no_grad():
            for x, _, _, paths in infer_loader:
                x = x.to(DEVICE)
                probs = torch.softmax(model(x), dim=1) # [B, N_Class]
                
                # 🔥 关键修改 3: Margin Check
                top2_vals, top2_idxs = torch.topk(probs, k=2, dim=1)
                
                for i in range(len(paths)):
                    p1_val = top2_vals[i, 0].item()
                    p2_val = top2_vals[i, 1].item()
                    p_cls = top2_idxs[i, 0].item()
                    p_path = paths[i]
                    
                    margin = p1_val - p2_val # 差距
                    
                    # 只有当置信度够高 AND 差距够大时才接受
                    if p1_val >= curr_threshold and margin >= MARGIN_THRESHOLD:
                        new_updates[p_path] = {'label': p_cls, 'conf': p1_val}
                        moved_count += 1
        
        # --- C. 状态更新 ---
        if moved_count > 0:
            dm.update_predictions(new_updates, round_idx)
            
            # 统计学分析
            cls_counts = [info['label'] for info in new_updates.values()]
            counter = collections.Counter(cls_counts)
            total = sum(counter.values())
            entropy = -sum((c/total) * np.log2(c/total) for c in counter.values())
            
            print(f"✅ Round {round_idx+1}: 标记 {moved_count} 个 | Margin>0.05 | Entropy: {entropy:.2f}")
        else:
            entropy = 0
            print(f"💤 Round {round_idx+1}: 无符合条件样本 (Margin strictness works!)")
            
        # 记录统计数据
        dm.history['labeled_count'].append(len(dm.df[dm.df['label'] != -1]))
        dm.history['entropy'].append(entropy)
        
        # 每轮更新图表
        plot_training_curves(dm.history)

    # ==========================================
    # 6. 结束
    # ==========================================
    print("\n🏁 训练结束！")
    user_input = input(f"导出数据到 {EXPORT_DIR}? (y/n): ")
    if user_input.lower() == 'y':
        export_results(dm, EXPORT_DIR)