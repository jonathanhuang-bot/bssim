// apps/evolve.cpp
// Replicator dynamics over the strategy profiles produced by bs_tournament.
//
// Fitness of strategy i given population x:
//   f_i(x) = sum_{j,k,l} x_j * x_k * x_l * A[i][j][k][l]
//
// Discrete replicator update:
//   x_i' = x_i * f_i(x) / f_avg(x)
//
// Runs first from the uniform distribution, then from `n_runs - 1` random
// points on the simplex (Dirichlet-uniform), to characterise attractors and
// basins of attraction.
//
// Usage: bs_evolve [--restrict=name1,name2,...] [payoffs.json] [n_runs] [max_steps] [seed]
//   --restrict     comma-separated strategy names to include (default: all)
//   payoffs.json   default: payoffs.json
//   n_runs         default: 20
//   max_steps      default: 2000
//   seed           default: random

#include <fmt/core.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;

// ---------------------------------------------------------------------------
// Payoff tensor
// ---------------------------------------------------------------------------

struct payoff_data {
    int                      K;
    std::vector<std::string> names;
    std::vector<std::string> abbrs;
    std::vector<double>      A;   // flat K^4 array

    double at(int i, int j, int k, int l) const {
        return A[((i * K + j) * K + k) * K + l];
    }
    double& at(int i, int j, int k, int l) {
        return A[((i * K + j) * K + k) * K + l];
    }
};

static payoff_data load_payoffs(std::string const& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error{"cannot open " + path};
    json j = json::parse(f);

    payoff_data d;
    d.K = j["n_profiles"];
    for (auto const& p : j["profiles"]) {
        d.names.push_back(p["name"]);
        d.abbrs.push_back(p["abbr"]);
    }
    d.A.assign(static_cast<std::size_t>(d.K * d.K * d.K * d.K), 0.0);

    // Entries are stored with opps[0] <= opps[1] <= opps[2].
    // Fill all 6 permutations so the triple sum in fitness needs no special casing.
    for (auto const& e : j["entries"]) {
        int  i  = e["focal"];
        int  a  = e["opps"][0], b = e["opps"][1], c = e["opps"][2];
        double w = e["win_rate"];
        int perms[6][3] = {{a,b,c},{a,c,b},{b,a,c},{b,c,a},{c,a,b},{c,b,a}};
        for (auto const& p : perms)
            d.at(i, p[0], p[1], p[2]) = w;
    }
    return d;
}

static std::vector<std::string> split_csv(std::string const& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty()) out.push_back(tok);
    return out;
}

static payoff_data restrict_to(payoff_data const& full,
                                std::vector<std::string> const& names)
{
    std::vector<int> idx;
    for (auto const& name : names) {
        auto it = std::find(full.names.begin(), full.names.end(), name);
        if (it == full.names.end())
            throw std::runtime_error{"unknown strategy: " + name};
        idx.push_back(static_cast<int>(it - full.names.begin()));
    }

    int M = static_cast<int>(idx.size());
    payoff_data r;
    r.K = M;
    for (int i : idx) {
        r.names.push_back(full.names[i]);
        r.abbrs.push_back(full.abbrs[i]);
    }
    r.A.assign(static_cast<std::size_t>(M * M * M * M), 0.0);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < M; ++j)
            for (int k = 0; k < M; ++k)
                for (int l = 0; l < M; ++l)
                    r.at(i, j, k, l) = full.at(idx[i], idx[j], idx[k], idx[l]);
    return r;
}

// ---------------------------------------------------------------------------
// Dynamics
// ---------------------------------------------------------------------------

static std::vector<double> fitness(payoff_data const& pd, std::vector<double> const& x) {
    int K = pd.K;
    std::vector<double> f(K, 0.0);
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j) {
            if (x[j] < 1e-15) continue;
            for (int k = 0; k < K; ++k) {
                if (x[k] < 1e-15) continue;
                double xjk = x[j] * x[k];
                for (int l = 0; l < K; ++l)
                    f[i] += xjk * x[l] * pd.at(i, j, k, l);
            }
        }
    return f;
}

// Returns max |Δx_i| after the step.
static double step(payoff_data const& pd, std::vector<double>& x) {
    auto f = fitness(pd, x);

    double f_avg = 0.0;
    for (int i = 0; i < pd.K; ++i) f_avg += x[i] * f[i];

    double delta = 0.0;
    for (int i = 0; i < pd.K; ++i) {
        double x_new = (f_avg > 0.0) ? x[i] * f[i] / f_avg : x[i];
        delta = std::max(delta, std::abs(x_new - x[i]));
        x[i]  = x_new;
    }

    // Renormalise to prevent floating-point drift.
    double s = std::accumulate(x.begin(), x.end(), 0.0);
    for (auto& xi : x) xi /= s;

    return delta;
}

// Run until convergence or max_steps; return number of steps taken.
static int run_dynamics(
    payoff_data const&   pd,
    std::vector<double>& x,
    int                  max_steps,
    double               epsilon,
    std::vector<std::vector<double>>* traj = nullptr)
{
    if (traj) traj->push_back(x);
    for (int t = 1; t <= max_steps; ++t) {
        double delta = step(pd, x);
        if (traj && (t % 10 == 0 || delta < epsilon)) traj->push_back(x);
        if (delta < epsilon) return t;
    }
    return max_steps;
}

// Uniform distribution on the K-simplex (Dirichlet-uniform).
static std::vector<double> random_simplex(int K, std::mt19937_64& rng) {
    std::exponential_distribution<double> exp{1.0};
    std::vector<double> x(K);
    for (auto& xi : x) xi = exp(rng);
    double s = std::accumulate(x.begin(), x.end(), 0.0);
    for (auto& xi : x) xi /= s;
    return x;
}

// ---------------------------------------------------------------------------
// Output helpers
// ---------------------------------------------------------------------------

static void print_state(payoff_data const& pd, std::vector<double> const& x,
                        double threshold = 0.005)
{
    for (int i = 0; i < pd.K; ++i)
        if (x[i] >= threshold)
            fmt::print("    {:<35} {:.4f}\n", pd.names[i], x[i]);
}

static bool approx_equal(std::vector<double> const& a,
                         std::vector<double> const& b,
                         double tol = 0.02)
{
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::abs(a[i] - b[i]) > tol) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    // Strip --restrict= before positional parsing.
    std::string restrict_arg;
    std::vector<char*> pos;
    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        if (a.starts_with("--restrict="))
            restrict_arg = std::string(a.substr(11));
        else
            pos.push_back(argv[i]);
    }

    std::string   payoffs_path = pos.size() > 0 ? pos[0]              : "payoffs.json";
    int           n_runs       = pos.size() > 1 ? std::stoi(pos[1])   : 20;
    int           max_steps    = pos.size() > 2 ? std::stoi(pos[2])   : 2000;
    std::uint64_t seed         = pos.size() > 3 ? std::stoull(pos[3]) : std::random_device{}();
    double epsilon = 1e-8;

    auto full_pd = load_payoffs(payoffs_path);
    payoff_data pd = restrict_arg.empty()
        ? full_pd
        : restrict_to(full_pd, split_csv(restrict_arg));
    int K = pd.K;
    std::mt19937_64 rng{seed};

    fmt::print("BS Simulator — Replicator Dynamics\n");
    if (!restrict_arg.empty())
        fmt::print("  Restricted to: {}\n", restrict_arg);
    fmt::print("  {} profiles, {} runs, max {} steps, seed {}\n\n", K, n_runs, max_steps, seed);

    // -------------------------------------------------------------------------
    // Run 1: uniform starting point (detailed trajectory)
    // -------------------------------------------------------------------------
    fmt::print("=== Run 1: uniform start ===\n\n");

    // Column header
    fmt::print("{:>5}", "step");
    for (int i = 0; i < K; ++i) fmt::print(" {:>6}", pd.abbrs[i]);
    fmt::print("\n{}\n", std::string(5 + 7 * K, '-'));

    auto x_uniform = std::vector<double>(K, 1.0 / K);
    std::vector<std::vector<double>> traj;

    // Print initial
    fmt::print("{:>5}", 0);
    for (int i = 0; i < K; ++i) fmt::print(" {:>6.3f}", x_uniform[i]);
    fmt::print("\n");

    // Step and print every 10
    int t = 0;
    double d = 1.0;
    traj.push_back(x_uniform);
    while (t < max_steps && d > epsilon) {
        d = step(pd, x_uniform);
        ++t;
        if (t % 10 == 0 || d <= epsilon) {
            fmt::print("{:>5}", t);
            for (int i = 0; i < K; ++i) fmt::print(" {:>6.3f}", x_uniform[i]);
            fmt::print("  d={:.1e}\n", d);
        }
        if (t % 50 == 0 || d <= epsilon) traj.push_back(x_uniform);
    }

    fmt::print("\nSurviving strategies (x >= 0.005):\n");
    print_state(pd, x_uniform);
    fmt::print("{} in {} steps\n\n",
               d <= epsilon ? "Converged" : "Did not converge", t);

    // -------------------------------------------------------------------------
    // Runs 2..n_runs: random starting points — find attractors
    // -------------------------------------------------------------------------
    fmt::print("=== Runs 2–{}: random starts ===\n\n", n_runs);

    struct attractor {
        std::vector<double> x;
        int                 count = 0;
    };
    std::vector<attractor> attractors;

    // Seed the first attractor from the uniform run.
    attractors.push_back({x_uniform, 1});

    for (int run = 2; run <= n_runs; ++run) {
        auto x = random_simplex(K, rng);
        run_dynamics(pd, x, max_steps, epsilon);

        bool found = false;
        for (auto& a : attractors) {
            if (approx_equal(a.x, x)) { ++a.count; found = true; break; }
        }
        if (!found) attractors.push_back({x, 1});
    }

    fmt::print("Found {} distinct attractor(s) across {} runs:\n\n", attractors.size(), n_runs);
    for (std::size_t ai = 0; ai < attractors.size(); ++ai) {
        fmt::print("  Attractor {} ({}/{} runs converged here):\n",
                   ai + 1, attractors[ai].count, n_runs);
        print_state(pd, attractors[ai].x);
        fmt::print("\n");
    }

    // -------------------------------------------------------------------------
    // Write JSON
    // -------------------------------------------------------------------------
    json j_out;
    j_out["seed"] = seed;
    j_out["profiles"] = json::array();
    for (int i = 0; i < K; ++i)
        j_out["profiles"].push_back({{"name", pd.names[i]}, {"abbr", pd.abbrs[i]}});

    // Trajectory (run 1)
    j_out["trajectory"] = json::array();
    int step_idx = 0;
    for (auto const& snap : traj) {
        j_out["trajectory"].push_back({{"step", step_idx * 50}, {"x", snap}});
        ++step_idx;
    }
    // Fix first and last step labels
    if (!j_out["trajectory"].empty()) {
        j_out["trajectory"][0]["step"] = 0;
        j_out["trajectory"].back()["step"] = t;
    }

    // Attractors
    j_out["attractors"] = json::array();
    for (auto const& a : attractors)
        j_out["attractors"].push_back({{"x", a.x}, {"runs", a.count}});

    std::ofstream out("dynamics.json");
    out << j_out.dump(2);
    fmt::print("Trajectory and attractors written to dynamics.json\n");
    return 0;
}
