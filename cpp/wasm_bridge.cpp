#include "core/global.h"
#include "core/config_parser.h"
#include "core/logger.h"
#include "core/rand.h"
#include "game/board.h"
#include "game/boardhistory.h"
#include "game/rules.h"
#include "search/asyncbot.h"
#include "search/search.h"
#include "search/reportedsearchvalues.h"
#include "search/timecontrols.h"
#include "program/setup.h"
#include "vcfsolver/VCFsolver.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

static unique_ptr<ConfigParser> g_cfg;
static unique_ptr<Logger> g_logger;
static unique_ptr<Rand> g_rand;
static NNEvaluator* g_nn = nullptr;
static AsyncBot* g_bot = nullptr;
static constexpr int64_t WEB_MAX_PLAYOUTS = 240000; // dynamic cap: 8k nodes/sec, 5k..240k
// 搜索节点预算随限时放宽：低限时保持原 5000 节点下限，长限时不再被 5000 节点提前截断。
// 桌面 56 线程约 3k visits/s；该预算只作安全上限，实际仍由时限控制，移动端低算力也不会超时。
static int64_t webPlayoutBudget(double seconds) {
  if(!(seconds > 0)) seconds = 3.0;
  int64_t budget = static_cast<int64_t>(seconds * 8000.0);
  if(budget < 5000) budget = 5000;
  if(budget > WEB_MAX_PLAYOUTS) budget = WEB_MAX_PLAYOUTS;
  return budget;
}
static int g_boardSize = 15;
static int g_basicRule = Rules::BASICRULE_FREESTYLE;
static vector<Loc> g_curMoves;
static Player g_curToPlay = P_BLACK;
static string g_lastError;
static char g_result[512];
static string g_analyzeResult;

static vector<string> split(const string& s, char delim) {
  vector<string> out;
  string cur;
  for(char c: s) {
    if(c == delim) { out.push_back(cur); cur.clear(); }
    else cur.push_back(c);
  }
  out.push_back(cur);
  return out;
}

static int basicRuleFromWebId(const char* ruleId) {
  string upper;
  if(ruleId != nullptr) {
    for(const char* p = ruleId; *p != '\0'; ++p) upper.push_back((char)toupper((unsigned char)*p));
  }
  if(upper == "STANDARD") return Rules::BASICRULE_STANDARD;
  if(upper == "RENJU") return Rules::BASICRULE_RENJU;
  if(upper == "SWAP2") return Rules::BASICRULE_STANDARD;
  if(upper == "SOOSORV" || upper == "SOOSORV8") return Rules::BASICRULE_RENJU;
  return Rules::BASICRULE_FREESTYLE;
}

static Loc parseCoord(const string& raw, int boardSize) {
  string s = raw;
  while(!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
  while(!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
  if(s == "pass" || s == "PASS") return Board::PASS_LOC;
  if(s.size() < 2) return Board::NULL_LOC;
  const char* letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  int x = -1;
  for(int i=0;i<26;i++) if(s[0] == letters[i] || s[0] == (char)(letters[i] + 32)) { x = i; break; }
  if(x < 0 || x >= boardSize) return Board::NULL_LOC;
  int num = atoi(s.c_str()+1);
  int y = boardSize - num;
  if(y < 0 || y >= boardSize) return Board::NULL_LOC;
  return Location::getLoc(x, y, boardSize);
}

struct ReplayMove { Loc loc; Player pla; bool hasColor; };

static ReplayMove parseReplayMove(const string& raw, int boardSize) {
  string s = raw;
  Player pla = P_BLACK;
  bool hasColor = false;
  size_t colon = s.find(':');
  if(colon != string::npos) {
    string color = s.substr(colon + 1);
    s = s.substr(0, colon);
    hasColor = true;
    pla = (color == "2" || color == "W" || color == "w") ? P_WHITE : P_BLACK;
  }
  return {parseCoord(s, boardSize), pla, hasColor};
}

static bool replayTargetMoves(const vector<ReplayMove>& target, string& error) {
  Board board(g_boardSize, g_boardSize);
  BoardHistory hist(board, P_BLACK, g_bot->getRootHist().rules);
  g_curMoves.clear();
  Player next = P_BLACK;
  for(const ReplayMove& rm: target) {
    Player pla = rm.hasColor ? rm.pla : next;
    if(!hist.isLegal(board, rm.loc, pla)) {
      error = "illegal move";
      return false;
    }
    hist.makeBoardMoveAssumeLegal(board, rm.loc, pla);
    g_curMoves.push_back(rm.loc);
    next = getOpp(pla);
  }
  g_curToPlay = next;
  g_bot->setPosition(g_curToPlay, board, hist);
  return true;
}

extern "C" {

int kg_init(const char* modelPath, const char* configPath, int boardSize, int threads, const char* ruleId) {
  try {
    g_lastError.clear();
    g_boardSize = boardSize;
    Board::initHash();
    VCFsolver::init();
    g_cfg.reset(new ConfigParser(configPath));
    g_logger.reset(new Logger(g_cfg.get()));
    g_rand.reset(new Rand());
    g_basicRule = basicRuleFromWebId(ruleId);
    Rules rules = Setup::loadSingleRules(*g_cfg);
    rules.basicRule = g_basicRule;
    SearchParams params = Setup::loadSingleParams(*g_cfg, Setup::SETUP_FOR_GTP);
    if(threads > 0) params.numThreads = threads;
    params.maxPlayouts = std::min<int64_t>(params.maxPlayouts, WEB_MAX_PLAYOUTS);
    params.maxPlayoutsPondering = std::min<int64_t>(params.maxPlayoutsPondering, WEB_MAX_PLAYOUTS);
    params.maxTimePondering = std::min(params.maxTimePondering, 1.0);
    Setup::initializeSession(*g_cfg);
    const int maxConcurrentEvals = params.numThreads * 2 + 16;
    const int defaultMaxBatchSize = 64;
    g_nn = Setup::initializeNNEvaluator(
      string(modelPath), string(modelPath), "", *g_cfg, *g_logger, *g_rand,
      maxConcurrentEvals, params.numThreads, boardSize, boardSize,
      defaultMaxBatchSize, true, false, Setup::SETUP_FOR_GTP);
    string seed = Global::uint64ToString(g_rand->nextUInt64());
    g_bot = new AsyncBot(params, g_nn, g_logger.get(), seed);
    Board board(boardSize, boardSize);
    BoardHistory hist(board, P_BLACK, rules);
    g_bot->setPosition(P_BLACK, board, hist);
    return 0;
  }
  catch(const std::exception& e) {
    g_lastError = e.what();
    return 1;
  }
  catch(...) {
    g_lastError = "unknown initialization error";
    return 1;
  }
}

const char* kg_last_error() { return g_lastError.c_str(); }

int kg_get_basic_rule() { return g_basicRule; }

void kg_reset() {
  if(g_bot == nullptr) return;
  Board board(g_boardSize, g_boardSize);
  BoardHistory hist(board, P_BLACK, g_bot->getRootHist().rules);
  g_bot->setPosition(P_BLACK, board, hist);
  g_curMoves.clear();
  g_curToPlay = P_BLACK;
}


void kg_ponder() {
  if(g_bot != nullptr) g_bot->ponder();
}

const char* kg_genmove(const char* movesCsv, int pla, double seconds, int applyMove) {
  try {
    if(g_bot == nullptr) { snprintf(g_result, sizeof(g_result), "{\"error\":\"not initialized\"}"); return g_result; }
    g_bot->stopAndWait();
    string moves = movesCsv ? movesCsv : "";
    vector<ReplayMove> target;
    for(const string& raw: split(moves, ',')) {
      if(raw.empty()) continue;
      ReplayMove rm = parseReplayMove(raw, g_boardSize);
      if(rm.loc == Board::NULL_LOC) continue;
      target.push_back(rm);
    }
    (void)pla;
    string replayError;
    if(!replayTargetMoves(target, replayError)) {
      snprintf(g_result, sizeof(g_result), "{\"error\":\"%s\"}", replayError.c_str());
      return g_result;
    }
    Player p = g_curToPlay;
    const double sec = seconds > 0 ? seconds : 3.0;
    if(Search* searchLimits = const_cast<Search*>(g_bot->getSearch())) {
      searchLimits->searchParams.maxPlayouts = webPlayoutBudget(sec);
    }
    // absoluteTime 会落入 Gomocup 时间管理分支：开局剩余空点很多、可分配时限被折到 0，
    // 导致 AI 实战每步几乎不思考。这里改为带加秒的 Fischer 上限，确保每步用满设定的限时。
    TimeControls tc = TimeControls::fischerCappedTime(sec + 1.0, sec, sec + 1.0, sec + 1.0);
    Loc move = g_bot->genMoveSynchronous(p, tc, 1.0);
    const Search* search = g_bot->getSearch();
    int64_t rootVisits = search ? search->getRootVisits() : 0;
    int64_t newVisits = search ? search->getLastSearchNumPlayouts() : 0;
    ReportedSearchValues values;
    bool haveValues = search && search->getRootValues(values);
    string coord = Location::toString(move, g_bot->getRootBoard());
    snprintf(g_result, sizeof(g_result),
      "{\"move\":\"%s\",\"visits\":%lld,\"rootVisits\":%lld,\"newVisits\":%lld,\"basicRule\":%d,\"win\":%.6f,\"loss\":%.6f,\"noResult\":%.6f}",
      coord.c_str(), (long long)newVisits, (long long)rootVisits, (long long)newVisits, g_basicRule,
      haveValues ? values.winValue : 0.0,
      haveValues ? values.lossValue : 0.0,
      haveValues ? values.noResultValue : 0.0);
    if(applyMove && move != Board::NULL_LOC) {
      if(g_bot->makeMove(move, p)) {
        g_curMoves.push_back(move);
        g_curToPlay = getOpp(p);
        // The web worker must stay idle between turns; do not start background pondering.
      }
    }
    return g_result;
  }
  catch(const std::exception& e) {
    snprintf(g_result, sizeof(g_result), "{\"error\":\"%s\"}", e.what());
    return g_result;
  }
  catch(...) {
    snprintf(g_result, sizeof(g_result), "{\"error\":\"search failed\"}");
    return g_result;
  }
}

const char* kg_analyze(const char* movesCsv, int pla, double seconds, int count) {
  try {
    if(g_bot == nullptr) {
      g_analyzeResult = "{\"error\":\"not initialized\"}";
      return g_analyzeResult.c_str();
    }
    g_bot->stopAndWait();
    string moves = movesCsv ? movesCsv : "";
    vector<ReplayMove> target;
    for(const string& raw: split(moves, ',')) {
      if(raw.empty()) continue;
      ReplayMove rm = parseReplayMove(raw, g_boardSize);
      if(rm.loc == Board::NULL_LOC) continue;
      target.push_back(rm);
    }
    (void)pla;
    string error;
    if(!replayTargetMoves(target, error)) {
      g_analyzeResult = "{\"error\":\"" + error + "\"}";
      return g_analyzeResult.c_str();
    }
    Player p = g_curToPlay;
    int analyzeCount = count;
    if(analyzeCount < 1) analyzeCount = 1;
    if(analyzeCount > 16) analyzeCount = 16;
    // 分析模式使用固定 maxTime 上限；absoluteTime 在 Gomocup 时间管理分支里会按步数折减，
    // 开局阶段会把可用时限压到 0，导致分析只跑几十个 visits 就结束。
    const double sec = seconds > 0 ? seconds : 3.0;
    if(Search* searchLimits = const_cast<Search*>(g_bot->getSearch())) {
      searchLimits->searchParams.maxPlayouts = webPlayoutBudget(sec);
    }
    int webVcfResult = 2;
    int webVcfSteps = 0;
    try {
      VCFsolver vcfSolver(g_bot->getRootHist().rules);
      uint8_t r = 2;
      uint16_t loc = 0;
      vcfSolver.solve(g_bot->getRootBoard(), (uint8_t)p, r, loc);
      webVcfResult = (int)r;
      if(r == 1 && vcfSolver.bestmovenum < 9999) {
        const Board& rootBoard = g_bot->getRootBoard();
        int myStones = 0;
        for(int yy = 0; yy < rootBoard.y_size; yy++) {
          for(int xx = 0; xx < rootBoard.x_size; xx++) {
            if(rootBoard.colors[(xx + 1) + (yy + 1) * (rootBoard.x_size + 1)] == (int)p) myStones++;
          }
        }
        const int myMoves = vcfSolver.bestmovenum - 1 - myStones;
        if(myMoves >= 1) webVcfSteps = 2 * myMoves - 1;
        if(webVcfSteps > 99) webVcfSteps = 99;
      }
    } catch(...) { webVcfResult = 3; webVcfSteps = 0; }
    TimeControls tc = TimeControls::fischerCappedTime(sec + 1.0, sec, sec + 1.0, sec + 1.0);
    g_bot->genMoveSynchronous(p, tc, 1.0);

    const Search* search = g_bot->getSearch();
    ReportedSearchValues rootValues;
    bool haveRootValues = search != nullptr && search->getRootValues(rootValues);
    int64_t rootVisits = search != nullptr ? search->getRootVisits() : 0;
    vector<AnalysisData> analysis;
    if(search != nullptr) search->getAnalysisData(analysis, analyzeCount, false, 1, false);

    int want = analyzeCount;
    ostringstream out;
    out << "{\"win\":" << (haveRootValues ? rootValues.winValue : 0.0)
        << ",\"loss\":" << (haveRootValues ? rootValues.lossValue : 0.0)
        << ",\"winLoss\":" << (haveRootValues ? rootValues.winLossValue : 0.0)
        << ",\"visits\":" << rootVisits
        << ",\"vcfResult\":" << webVcfResult
        << ",\"vcfSteps\":" << webVcfSteps
        << ",\"candidates\":[";
    bool first = true;
    for(const AnalysisData& data: analysis) {
      if(want <= 0) break;
      if(data.move == Board::NULL_LOC) continue;
      if(!first) out << ",";
      first = false;
      string coord = Location::toString(data.move, g_bot->getRootBoard());
      out << "{\"move\":\"" << coord << "\",\"visits\":" << data.numVisits
          << ",\"policy\":" << std::fixed << std::setprecision(6) << data.policyPrior
          << ",\"winLoss\":" << std::fixed << std::setprecision(6) << data.winLossValue << "}";
      --want;
    }
    out << "]}";
    g_analyzeResult = out.str();
    return g_analyzeResult.c_str();
  }
  catch(const std::exception& e) {
    g_analyzeResult = "{\"error\":\"" + string(e.what()) + "\"}";
    return g_analyzeResult.c_str();
  }
  catch(...) {
    g_analyzeResult = "{\"error\":\"search failed\"}";
    return g_analyzeResult.c_str();
  }
}

void kg_free() {
  delete g_bot; g_bot = nullptr;
  delete g_nn; g_nn = nullptr;
  g_logger.reset();
  g_cfg.reset();
  g_rand.reset();
}

}
