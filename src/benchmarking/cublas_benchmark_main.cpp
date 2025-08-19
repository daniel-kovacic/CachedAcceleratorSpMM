#include <benchmarking/cublas_benchmark.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file.csv> <K>\n";
        return 1;
    }

    std::string filename = argv[1];
    long N = std::stoi(argv[2]);

    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << "\n";
        return 1;
    }

    std::string line;
    if (!std::getline(file, line)) {
        std::cerr << "Error: File is empty\n";
        return 1;
    }

    std::stringstream ss(line);
    std::string value;
    std::vector<int> numbers;

    while (std::getline(ss, value, ',')) {
        try {
            numbers.push_back(std::stoi(value));
        } catch (...) {
            break;
        }
    }

    if (numbers.size() < 2) {
        std::cerr << "Error: Not enough values in first row\n";
        return 1;
    }

    long M = numbers[0];
    long K = numbers[1];

    runBenchmark(M, N, K);

    return 0;
}
