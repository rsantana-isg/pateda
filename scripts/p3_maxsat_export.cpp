#include <iostream>
#include <vector>
#include <array>
#include <numeric>
#include <random>
#include <cmath>

using namespace std;

// Matches P3's exact MAXSAT generation (Brian Goldman's code in Evaluation.cpp)
int float_round(float val, int precision = 65536) {
    return static_cast<int>(round(val * precision) / precision);
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <length> <seed> [clause_ratio=4.27]" << endl;
        return 1;
    }
    size_t length = stoi(argv[1]);
    int seed = stoi(argv[2]);
    float clause_ratio = argc > 3 ? stof(argv[3]) : 4.27f;
    int precision = 65536;

    size_t num_clauses = float_round(clause_ratio * length, precision);

    mt19937 rand(seed);

    // Random target solution
    uniform_int_distribution<int> rbit(0, 1);
    vector<bool> solution(length);
    for (size_t i = 0; i < length; ++i) {
        solution[i] = rbit(rand);
    }

    vector<int> options(length);
    iota(options.begin(), options.end(), 0);

    uniform_int_distribution<> dist[] = {
        uniform_int_distribution<>(0, length - 1),
        uniform_int_distribution<>(1, length - 1),
        uniform_int_distribution<>(2, length - 1)
    };

    vector<array<int, 3>> sign_options = {
        { {0, 0, 1} }, { {0, 1, 0} }, { {1, 0, 0} },
        { {1, 0, 0} }, { {0, 1, 1} }, { {1, 1, 1} }
    };
    uniform_int_distribution<> sign_select(0, sign_options.size() - 1);

    cout << num_clauses << " " << length << "\n";
    for (size_t i = 0; i < num_clauses; ++i) {
        int select = sign_select(rand);
        for (int c = 0; c < 3; ++c) {
            swap(options[c], options[dist[c](rand)]);
            int var = options[c];
            bool sign = (sign_options[select][c] == solution[var]);
            // var is 0-indexed variable; sign is boolean (1 if literal is true when var=1, 0 if negated)
            cout << var << " " << (sign ? 1 : 0) << (c < 2 ? " " : "\n");
        }
    }
    return 0;
}
