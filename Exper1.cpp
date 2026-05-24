#include <iostream>
#include <vector>
#include <queue>
#include <cmath>
#include <set>
#include <algorithm>
#include <string>

using namespace std;

// 定义状态节点
struct Node
{
    vector<vector<int>> board; // 3x3的棋盘，0代表空格
    int x, y;                  // 空格所在的二维坐标 (x, y)
    int g;                     // g(n)：从初始状态到当前状态的实际步数
    int h;                     // h(n)：当前状态到目标状态的估计步数
    int f;                     // f(n) = g(n) + h(n)：总估价
    Node *parent;              // 指向父节点的指针，用于最后回溯输出路径

    // 构造函数
    Node(vector<vector<int>> _board, int _x, int _y, int _g, int _h, Node *_parent)
        : board(_board), x(_x), y(_y), g(_g), h(_h), parent(_parent)
    {
        f = g + h;
    }
};

// 为优先队列（Open表）定义比较规则：f值越小，优先级越高
struct cmp
{
    bool operator()(Node *a, Node *b)
    {
        return a->f > b->f; // 最小堆
    }
};

// 辅助函数：将二维棋盘转换为字符串，方便存入 Closed 表（判断是否重复访问过）
string boardToString(const vector<vector<int>> &board)
{
    string s = "";
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            s += to_string(board[i][j]);
        }
    }
    return s;
}

// 提前声明目标状态，供后续函数使用
vector<vector<int>> goal_state;
// 估价函数选择开关：1 代表使用“曼哈顿距离”，2 代表使用“不在位数字个数”
int heuristic_type = 2;

// 估价函数1：计算当前状态与目标状态的曼哈顿距离
int getManhattanDistance(const vector<vector<int>> &current_board)
{
    int h = 0;
    // 遍历当前棋盘的每一个格子
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            int val = current_board[i][j];
            // 只计算非空格数字（1-8）的距离
            if (val != 0)
            {
                // 在目标棋盘 goal_state 中寻找当前数字 val 的正确位置
                for (int r = 0; r < 3; r++)
                {
                    for (int c = 0; c < 3; c++)
                    {
                        if (goal_state[r][c] == val)
                        {
                            // 累加行差值的绝对值和列差值的绝对值
                            h += abs(i - r) + abs(j - c);
                        }
                    }
                }
            }
        }
    }
    return h;
}

// 估价函数2：计算不在位数字的个数 (Misplaced Tiles)
int getMisplacedTiles(const vector<vector<int>> &current_board)
{
    int h = 0;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            int val = current_board[i][j];
            // 只比较非空格数字（1-8），如果不等于目标状态对应位置的数字，h就+1
            if (val != 0 && val != goal_state[i][j])
            {
                h++;
            }
        }
    }
    return h;
}

// 定义上、下、左、右四个移动方向 (x代表行号，y代表列号)
// dx: 行的变化量；dy: 列的变化量
// 分别对应: 上(-1, 0), 下(1, 0), 左(0, -1), 右(0, 1)
const int dx[4] = {-1, 1, 0, 0};
const int dy[4] = {0, 0, -1, 1};

// 扩展当前节点，获取所有合法的下一步状态
vector<Node *> getNeighbors(Node *current)
{
    vector<Node *> neighbors;

    // 尝试四个方向
    for (int i = 0; i < 4; i++)
    {
        int nx = current->x + dx[i]; // 新的行号
        int ny = current->y + dy[i]; // 新的列号

        // 判断移动后是否越界（必须在 0~2 之间）
        if (nx >= 0 && nx < 3 && ny >= 0 && ny < 3)
        {
            // 拷贝一份当前棋盘
            vector<vector<int>> new_board = current->board;
            // 将空格（0）与目标位置的数字交换
            swap(new_board[current->x][current->y], new_board[nx][ny]);

            // 计算子节点的花费
            int new_g = current->g + 1; // 实际走过的步数 + 1
            int new_h;
            if (heuristic_type == 1)
            {
                new_h = getManhattanDistance(new_board);
            }
            else
            {
                new_h = getMisplacedTiles(new_board);
            }
            // 生成新的子节点，并将当前节点 current 设置为它的 parent
            Node *child = new Node(new_board, nx, ny, new_g, new_h, current);
            neighbors.push_back(child);
        }
    }

    return neighbors;
}

// 辅助函数：计算展开为一维数组后的逆序数（忽略空格0）
int getInversions(const vector<vector<int>> &board)
{
    vector<int> arr;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            if (board[i][j] != 0)
            {
                arr.push_back(board[i][j]);
            }
        }
    }
    int inversions = 0;
    for (int i = 0; i < arr.size(); i++)
    {
        for (int j = i + 1; j < arr.size(); j++)
        {
            if (arr[i] > arr[j])
            {
                inversions++;
            }
        }
    }
    return inversions;
}

// 判定是否有解：初始状态和目标状态的逆序数奇偶性必须相同
bool isSolvable(const vector<vector<int>> &start, const vector<vector<int>> &goal)
{
    return (getInversions(start) % 2) == (getInversions(goal) % 2);
}

// A* 算法核心逻辑
Node *aStarSearch(Node *start_node)
{
    // Open表：优先队列，存放待扩展的节点（基于之前定义的 cmp，f值小的优先）
    priority_queue<Node *, vector<Node *>, cmp> open_list;
    // Closed表：存放已经访问过的节点状态（字符串形式），防止死循环
    set<string> closed_list;

    // 将初始节点放入 Open 表
    open_list.push(start_node);

    while (!open_list.empty())
    {
        // 1. 从 Open 表中取出 f 值最小的节点
        Node *current = open_list.top();
        open_list.pop();

        string current_state_str = boardToString(current->board);

        // 2. 如果这个状态之前已经访问过，就直接跳过
        if (closed_list.find(current_state_str) != closed_list.end())
        {
            continue;
        }

        // 3. 检查是否到达目标状态 (h == 0 意味着曼哈顿距离为0，即完全一致)
        if (current->h == 0)
        {
            return current; // 找到则返回这个目标节点
        }

        // 4. 将当前状态加入 Closed 表，标记为已处理
        closed_list.insert(current_state_str);

        // 5. 扩展当前节点，获取所有可能的下一步动作
        vector<Node *> neighbors = getNeighbors(current);

        for (Node *neighbor : neighbors)
        {
            string neighbor_str = boardToString(neighbor->board);
            // 如果子节点状态还没有被处理过，则加入 Open 表等待未来的探索
            if (closed_list.find(neighbor_str) == closed_list.end())
            {
                open_list.push(neighbor);
            }
            else
            {
                // 如果已经走过了，这个刚刚生成的节点就没用了，释放内存防止泄露
                delete neighbor;
            }
        }
    }

    // 如果把所有可能的状态都走完了还没找到，说明无解
    return nullptr;
}

// 辅助函数：按要求格式打印棋盘，将 0 输出为空格
void printBoard(const vector<vector<int>> &board)
{
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            if (board[i][j] == 0)
            {
                cout << " "; // 遇到0打印空格
            }
            else
            {
                cout << board[i][j];
            }
        }
        cout << endl;
    }
}

// 路径回溯与输出函数
void printPath(Node *goal_node)
{
    vector<Node *> path;
    Node *current = goal_node;

    // 顺着 parent 指针一路找回初始状态
    while (current != nullptr)
    {
        path.push_back(current);
        current = current->parent;
    }

    // 因为是从后往前找的，所以需要反转一下顺序
    reverse(path.begin(), path.end());

    // 按照实验要求的格式输出
    cout << "原图：" << endl;
    printBoard(path[0]->board);

    cout << "移动过程：" << endl;
    for (size_t i = 1; i < path.size(); i++)
    {
        cout << "Step " << i << ":" << endl;
        printBoard(path[i]->board);
    }

    cout << "移动结束!" << endl;
}

int main()
{
    system("chcp 65001 > nul");

    // 测试用例1 目标状态
    goal_state = {
        {1, 2, 3},
        {4, 5, 6},
        {7, 8, 0}};

    // 测试用例1 初始状态
    vector<vector<int>> start_board = {
        {1, 0, 2},
        {3, 4, 5},
        {6, 7, 8}};

    // 【核心修复】：让程序自动寻找初始状态中空格(0)的坐标
    int start_x = -1, start_y = -1;
    for (int i = 0; i < 3; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            if (start_board[i][j] == 0)
            {
                start_x = i;
                start_y = j;
            }
        }
    }

    // 计算初始状态的 h 值，并创建起点 Node
    int initial_h;
    if (heuristic_type == 1)
    {
        initial_h = getManhattanDistance(start_board);
    }
    else
    {
        initial_h = getMisplacedTiles(start_board);
    }

    Node *start_node = new Node(start_board, start_x, start_y, 0, initial_h, nullptr);

    // 提前判定是否有解
    if (!isSolvable(start_board, goal_state))
    {
        cout << "【无解判定】根据逆序数理论，初始状态和目标状态的逆序数奇偶性不同，此问题无解！" << endl;
        system("pause");
        return 0; // 直接结束程序，避免浪费算力
    }

    // 调用 A* 算法求解
    Node *final_node = aStarSearch(start_node);

    // 判断是否找到解并输出
    if (final_node != nullptr)
    {
        printPath(final_node);
    }
    else
    {
        cout << "此问题无解！" << endl;
    }

    system("pause");
    return 0;
}