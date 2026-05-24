import numpy as np


class QLearning(object):
    def __init__(self, state_dim, action_dim, cfg):
        self.action_dim = action_dim  # dimension of acgtion
        self.lr = cfg.lr  # learning rate
        self.gamma = cfg.gamma # 衰减系数
        self.epsilon_start = 1.0  # 训练初期的探索率 (100%随机乱跑)
        self.epsilon_end = 0.05   # 训练末期的探索率 (保留5%的随机探索)
        self.epsilon_decay = 3000 # 衰减速度控制 (大约在3000步后衰减到最小)
        self.sample_count = 0
        self.Q_table = np.zeros((state_dim, action_dim))  # Q表格

    def choose_action(self, state):
        ####################### 智能体的决策函数 #######################
        self.sample_count += 1
        
        # 动态计算当前的 epsilon (指数衰减机制)
        # 前期 epsilon 接近 1，促使智能体遍历每个角落；后期逐渐趋近 0.05
        self.epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                       np.exp(-1. * self.sample_count / self.epsilon_decay)
        
        if np.random.uniform(0, 1) < self.epsilon:
            action = np.random.choice(self.action_dim)  # 随机探索
        else:
            action = np.argmax(self.Q_table[state])     # 利用现有经验
        return action
    
    def predict(self, state):
        """
        测试/评估阶段的决策函数
        测试时不需要随机探索，直接选取当前Q表格中价值最大的动作
        注：train.py 的 eval 函数中调用了此方法，所以必须添加
        """
        return np.argmax(self.Q_table[state])

    def update(self, state, action, reward, next_state, done):
        ############################ Q表格的更新方法 ##################################
        # 获取当前Q值 (Predict)
        Q_predict = self.Q_table[state, action]
        
        if done:
            Q_target = reward  # 到达终点，没有下一个状态
        else:
            # Q-learning 是 off-policy，直接使用 next_state 的最大 Q 值
            Q_target = reward + self.gamma * np.max(self.Q_table[next_state])
            
        # 时序差分公式更新
        self.Q_table[state, action] += self.lr * (Q_target - Q_predict)

    def save(self, path):
        np.save(path + "Q_table.npy", self.Q_table)

    def load(self, path):
        self.Q_table = np.load(path + "Q_table.npy")
