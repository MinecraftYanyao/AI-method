import numpy as np
from collections import Counter

# 自定义数据读取函数
def load_custom_data(filename):
    data = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            # 跳过包含 '[' 或 ']' 的行，以及空行
            if '[' in line or ']' in line or not line:
                continue
            # 移除行尾可能存在的分号
            line = line.replace(';', '')
            # 分割数据（支持空格或制表符）
            parts = line.split()
            if parts:
                data.append([float(x) for x in parts])
    return np.array(data)

# 计算熵
def calc_entropy(labels):
    counts = Counter(labels)
    probs = [count / len(labels) for count in counts.values()]
    return -sum(p * np.log2(p) for p in probs)

# 计算信息增益率
def calc_gain_ratio(data, feature_idx, split_val):
    total_entropy = calc_entropy(data[:, -1])
    
    left_mask = data[:, feature_idx] <= split_val
    right_mask = data[:, feature_idx] > split_val
    
    left_data, right_data = data[left_mask], data[right_mask]
    
    if len(left_data) == 0 or len(right_data) == 0:
        return 0
    
    p_left = len(left_data) / len(data)
    p_right = len(right_data) / len(data)
    
    conditional_entropy = p_left * calc_entropy(left_data[:, -1]) + p_right * calc_entropy(right_data[:, -1])
    gain = total_entropy - conditional_entropy
    
    # 分裂信息 (Split Info)
    split_info = - (p_left * np.log2(p_left) + p_right * np.log2(p_right))
    
    return gain / split_info if split_info != 0 else 0

# 寻找最佳分裂点
def choose_best_split(data):
    best_gain_ratio = -1
    best_feature = -1
    best_split_val = -1
    
    num_features = data.shape[1] - 1
    for i in range(num_features):
        unique_vals = sorted(np.unique(data[:, i]))
        for j in range(len(unique_vals) - 1):
            split_val = (unique_vals[j] + unique_vals[j+1]) / 2
            gr = calc_gain_ratio(data, i, split_val)
            if gr > best_gain_ratio:
                best_gain_ratio = gr
                best_feature = i
                best_split_val = split_val
                
    return best_feature, best_split_val

# 递归构建决策树
def create_tree(data, depth, max_depth=5):
    labels = data[:, -1]
    
    if len(Counter(labels)) == 1:
        return int(labels[0])
    
    if depth >= max_depth:
        return int(Counter(labels).most_common(1)[0][0])
    
    feature_idx, split_val = choose_best_split(data)
    
    if feature_idx == -1:
        return int(Counter(labels).most_common(1)[0][0])
    
    tree = {
        'feature': feature_idx,
        'split': split_val,
        'left': create_tree(data[data[:, feature_idx] <= split_val], depth + 1, max_depth),
        'right': create_tree(data[data[:, feature_idx] > split_val], depth + 1, max_depth)
    }
    return tree

# 预测
def predict(tree, sample):
    if not isinstance(tree, dict):
        return tree
    if sample[tree['feature']] <= tree['split']:
        return predict(tree['left'], sample)
    else:
        return predict(tree['right'], sample)

# 打印树
def print_tree(tree, indent="  "):
    if not isinstance(tree, dict):
        print(f" 类别: {tree}")
        return
    print(f"\n{indent}特征[{tree['feature']}] <= {tree['split']:.2f}:", end="")
    print_tree(tree['left'], indent + "    ")
    print(f"{indent}特征[{tree['feature']}] >  {tree['split']:.2f}:", end="")
    print_tree(tree['right'], indent + "    ")

# --- 执行主程序 ---
if __name__ == "__main__":
    # 使用新定义的加载函数
    train_data = load_custom_data('traindata.txt')
    test_data = load_custom_data('testdata.txt')

    print(f"训练集规模: {train_data.shape}")
    print(f"测试集规模: {test_data.shape}")

    # 构建树
    my_tree = create_tree(train_data, depth=0, max_depth=5)
    
    # 输出树结构
    print("\n--- 决策树结构展示 ---")
    print_tree(my_tree)
    
    # 计算准确率
    correct = 0
    for sample in test_data:
        prediction = predict(my_tree, sample[:-1])
        if prediction == int(sample[-1]):
            correct += 1
    
    accuracy = correct / len(test_data)
    print(f"\n--- 实验结果 ---")
    print(f"最终分类准确率: {accuracy:.2%}")