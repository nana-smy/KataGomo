// Supports 5-22 board sizes in the web UI.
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
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

static unique_ptr<ConfigParser> g_cfg;
static unique_ptr<Logger> g_logger;
static unique_ptr<Rand> g_rand;
static NNEvaluator* g_nn = nullptr;
static AsyncBot* g_bot = nullptr;
static int64_t g_maxNodes = 0;
static std::mutex g_rtMutex;
static string g_rtJson = "{\"running\":true,\"visits\":0,\"win\":0.5,\"winLoss\":0,\"candidates\":[]}";
static std::atomic<bool> g_asyncDone(false);
static std::atomic<int> g_asyncMove(-1);
static std::atomic<int> g_asyncApply(0);
static std::atomic<bool> g_asyncError(false);
static string g_asyncErrorText;
static bool g_asyncApplied = false;
static Player g_asyncPla = P_BLACK;
static constexpr int64_t WEB_MAX_PLAYOUTS = 240000; // dynamic cap: 8k nodes/sec, 5k..240k
// 搜索节点预算随限时放宽：低限时保持原 5000 节点下限，长限时不再被 5000 节点提前截断。
// 桌面 56 线程约 3k visits/s；该预算只作安全上限，实际仍由时限控制，移动端低算力也不会超时。
static int64_t webPlayoutBudget(double seconds) {
  if(!(seconds > 0)) seconds = 3.0;
  int64_t budget = static_cast<int64_t>(seconds * 8000.0);
  if(budget < 5000) budget = 5000;
  if(budget > WEB_MAX_PLAYOUTS) budget = WEB_MAX_PLAYOUTS;
  if(g_maxNodes > 0 && budget > g_maxNodes) budget = g_maxNodes;
  if(budget < 1) budget = 1;
  return budget;
}
static int g_boardSize = 15;
static int g_basicRule = Rules::BASICRULE_FREESTYLE;
static int g_maxDepth = 0;
static int g_openingProtocol = 0; // 0 none, 1 swap2, 2 swapfirst, 3 soosorv-8
static vector<Loc> g_curMoves;
static Player g_curToPlay = P_BLACK;
static int g_handicap = 0;
static int g_candidateRange = 5;
static double g_ponderSeconds = 5.0;
static string g_lastError;
static char g_result[32768];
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

static string upperWebId(const char* ruleId) {
  string upper;
  if(ruleId != nullptr) {
    for(const char* p = ruleId; *p != '\0'; ++p) upper.push_back((char)toupper((unsigned char)*p));
  }
  return upper;
}

static int openingProtocolFromWebId(const char* ruleId) {
  string upper = upperWebId(ruleId);
  if(upper == "SWAP2") return 1;
  if(upper == "SWAPFIRST" || upper == "SWAPFIRST1" || upper == "SWAPAFTERFIRST") return 2;
  if(upper == "SOOSORV" || upper == "SOOSORV8" || upper == "SOOSORV-8") return 3;
  return 0;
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
static vector<ReplayMove> g_lastTarget;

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

static bool sameTarget(const vector<ReplayMove>& target) {
  if(target.size() != g_lastTarget.size()) return false;
  for(size_t i = 0; i < target.size(); i++) {
    if(target[i].loc != g_lastTarget[i].loc || target[i].pla != g_lastTarget[i].pla) return false;
  }
  return true;
}

static bool replayTargetMoves(const vector<ReplayMove>& target, string& error) {
  Board board(g_boardSize, g_boardSize);
  BoardHistory hist(board, P_BLACK, g_bot->getRootHist().rules);
  g_curMoves.clear();
  g_lastTarget.clear();
  Player next = P_BLACK;
  for(const ReplayMove& rm: target) {
    Player pla = rm.hasColor ? rm.pla : next;
    if(!hist.isLegal(board, rm.loc, pla)) {
      error = "illegal move";
      return false;
    }
    hist.makeBoardMoveAssumeLegal(board, rm.loc, pla);
    g_curMoves.push_back(rm.loc);
    g_lastTarget.push_back({rm.loc, pla, true});
    next = getOpp(pla);
  }
  g_curToPlay = next;
  g_bot->setPosition(g_curToPlay, board, hist);
  return true;
}

// Soosorv-8 标准 26 开局（15x15 归一化坐标，中心为 7,7）：{w2x,w2y,b3x,b3y}
static const int OPENING_BOOK_26[26][4] = {
  {7,6,7,5},{7,6,8,5},{7,6,9,5},{7,6,8,6},{7,6,9,6},{7,6,8,7},{7,6,9,7},
  {7,6,7,8},{7,6,8,8},{7,6,9,8},{7,6,7,9},{7,6,8,9},{7,6,9,9},
  {8,6,9,5},{8,6,9,6},{8,6,8,7},{8,6,9,7},{8,6,6,8},{8,6,7,8},{8,6,8,8},
  {8,6,9,8},{8,6,5,9},{8,6,6,9},{8,6,7,9},{8,6,8,9},{8,6,9,9}
};

static void openingBookSymmetry(int t, int x, int y, int& ox, int& oy) {
  const int c = 14;
  switch(t) {
    case 0: ox=x; oy=y; break;
    case 1: ox=c-x; oy=y; break;
    case 2: ox=x; oy=c-y; break;
    case 3: ox=c-x; oy=c-y; break;
    case 4: ox=y; oy=x; break;
    case 5: ox=c-y; oy=x; break;
    case 6: ox=y; oy=c-x; break;
    default: ox=c-y; oy=c-x; break;
  }
}

static bool isStandardOpeningAt(int size, int b1x, int b1y, int w2x, int w2y, int b3x, int b3y) {
  const int cx = (size - 1) / 2;
  const int cy = (size - 1) / 2;
  if(b1x != cx || b1y != cy) return false;
  const int nx2 = w2x - cx + 7, ny2 = w2y - cy + 7;
  const int nx3 = b3x - cx + 7, ny3 = b3y - cy + 7;
  for(int t = 0; t < 8; t++) {
    int wx, wy, bx, by;
    openingBookSymmetry(t, nx2, ny2, wx, wy);
    openingBookSymmetry(t, nx3, ny3, bx, by);
    for(int i = 0; i < 26; i++) {
      if(OPENING_BOOK_26[i][0] == wx && OPENING_BOOK_26[i][1] == wy &&
         OPENING_BOOK_26[i][2] == bx && OPENING_BOOK_26[i][3] == by) return true;
    }
  }
  return false;
}

// 仅 Soosorv-8 前三手：黑1天元，白2在 3x3，黑3在 5x5 且构成 26 标准开局之一。
static bool openingRootMoveAllowed(int x, int y, int stoneCount) {
  if(g_openingProtocol != 3) return true;
  const int size = g_boardSize;
  const int cx = (size - 1) / 2;
  const int cy = (size - 1) / 2;
  if(stoneCount <= 0) return x == cx && y == cy;
  if(stoneCount == 1) return max(abs(x - cx), abs(y - cy)) <= 1;
  if(stoneCount == 2) {
    if(g_lastTarget.size() < 2) return true;
    Loc b1 = g_lastTarget[0].loc;
    Loc w2 = g_lastTarget[1].loc;
    if(b1 == Board::NULL_LOC || b1 == Board::PASS_LOC || w2 == Board::NULL_LOC || w2 == Board::PASS_LOC) return true;
    if(max(abs(x - cx), abs(y - cy)) > 2) return false;
    return isStandardOpeningAt(size,
      Location::getX(b1, size), Location::getY(b1, size),
      Location::getX(w2, size), Location::getY(w2, size), x, y);
  }
  return true;
}

static bool applyCandidateRange() {
  if(g_bot == nullptr) return false;
  vector<int> bVec, wVec;
  const bool hasRange = g_candidateRange < 5;
  if(hasRange) {
    const Board& board = g_bot->getRootBoard();
    const int sz = board.x_size;
    int stoneCount = 0;
    for(int y = 0; y < board.y_size; y++) for(int x = 0; x < sz; x++) {
      if(board.colors[Location::getLoc(x, y, sz)] != C_EMPTY) stoneCount++;
    }
    bVec.assign(Board::MAX_ARR_SIZE, 100000);
    wVec.assign(Board::MAX_ARR_SIZE, 100000);
    int allowed = 0;
    for(int y = 0; y < board.y_size; y++) for(int x = 0; x < sz; x++) {
      Loc loc = Location::getLoc(x, y, sz);
      if(board.colors[loc] != C_EMPTY) continue;
      bool ok = (stoneCount == 0) && (abs(x - sz/2) <= 1 && abs(y - board.y_size/2) <= 1);
      for(int yy = 0; !ok && yy < board.y_size; yy++) for(int xx = 0; ok || xx < sz; xx++) {
        if(board.colors[Location::getLoc(xx, yy, sz)] == C_EMPTY) continue;
        int dx = abs(x - xx), dy = abs(y - yy), mx = max(dx, dy), mn = min(dx, dy);
        if(g_candidateRange == 0) ok = mx <= 2;
        else if(g_candidateRange == 1) ok = (mx <= 2) || (mx <= 3 && mn <= 1);
        else if(g_candidateRange == 2) ok = mx <= 3;
        else if(g_candidateRange == 3) ok = (mx <= 3) || (mx <= 4 && mn <= 1);
        else if(g_candidateRange == 4) ok = mx <= 4;
        if(ok) break;
      }
      if(ok) { bVec[loc] = 0; wVec[loc] = 0; allowed++; }
    }
    if(allowed == 0) { bVec.clear(); wVec.clear(); }
    else {
      bVec[Board::PASS_LOC] = 0; wVec[Board::PASS_LOC] = 0;
      bVec[Board::NULL_LOC] = 0; wVec[Board::NULL_LOC] = 0;
    }
  }

  // 引擎级 Soosorv-8 开局约束：用 avoidMoveUntil=1 仅在根节点禁用非法开局点，不影响后续 CFG 搜索。
  if(g_openingProtocol == 3) {
    const Board& board = g_bot->getRootBoard();
    const int sz = board.x_size;
    int stoneCount = 0;
    for(int y = 0; y < board.y_size; y++) for(int x = 0; x < sz; x++) {
      if(board.colors[Location::getLoc(x, y, sz)] != C_EMPTY) stoneCount++;
    }
    if(stoneCount < 3) {
      vector<int> baseB = bVec.empty() ? vector<int>(Board::MAX_ARR_SIZE, 0) : bVec;
      vector<int> baseW = wVec.empty() ? vector<int>(Board::MAX_ARR_SIZE, 0) : wVec;
      vector<int> openB = baseB, openW = baseW;
      int allowedOpening = 0;
      for(int y = 0; y < board.y_size; y++) for(int x = 0; x < sz; x++) {
        Loc loc = Location::getLoc(x, y, sz);
        if(board.colors[loc] != C_EMPTY) continue;
        if(openingRootMoveAllowed(x, y, stoneCount)) allowedOpening++;
        else {
          if(openB[loc] == 0) openB[loc] = 1;
          if(openW[loc] == 0) openW[loc] = 1;
        }
      }
      // 非法/异常历史若没有任何合法开局点就不额外封锁，避免引擎完全无着可走。
      if(allowedOpening > 0) {
        if(openB[Board::PASS_LOC] == 0) openB[Board::PASS_LOC] = 1;
        if(openW[Board::PASS_LOC] == 0) openW[Board::PASS_LOC] = 1;
        bVec.swap(openB); wVec.swap(openW);
      }
    }
  }
  g_bot->setAvoidMoveUntilByLoc(bVec, wVec);
  return true;
}

static void applySearchDepth() {
  if(g_bot == nullptr) return;
  if(Search* search = const_cast<Search*>(g_bot->getSearch())) {
    if(search->searchParams.maxDepth != g_maxDepth) {
      search->searchParams.maxDepth = g_maxDepth;
      search->clearSearch();
    }
  }
}

static bool preparePosition(const vector<ReplayMove>& target, string& error) {
  if(!sameTarget(target)) {
    if(!replayTargetMoves(target, error)) return false;
  } else {
    g_bot->stopAndWait();
  }
  applySearchDepth();
  applyCandidateRange();
  return true;
}

extern "C" {

int kg_init(const char* modelPath, const char* configPath, int boardSize, int threads, const char* ruleId) {
  try {
    g_lastError.clear();
    g_boardSize = boardSize;
    g_curMoves.clear();
    g_lastTarget.clear();
    g_curToPlay = P_BLACK;
    Board::initHash();
    VCFsolver::init();
    g_cfg.reset(new ConfigParser(configPath));
    g_logger.reset(new Logger(g_cfg.get()));
    g_rand.reset(new Rand());
    g_basicRule = basicRuleFromWebId(ruleId);
    g_openingProtocol = openingProtocolFromWebId(ruleId);
    Rules rules = Setup::loadSingleRules(*g_cfg);
    rules.basicRule = g_basicRule;
    SearchParams params = Setup::loadSingleParams(*g_cfg, Setup::SETUP_FOR_GTP);
    if(threads > 0) params.numThreads = threads;
    params.maxDepth = g_maxDepth;
    params.maxPlayouts = std::min<int64_t>(params.maxPlayouts, WEB_MAX_PLAYOUTS);
    params.maxPlayoutsPondering = std::min<int64_t>(params.maxPlayoutsPondering, WEB_MAX_PLAYOUTS);
    params.maxTimePondering = g_ponderSeconds;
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
int kg_get_opening_protocol() { return g_openingProtocol; }

void kg_reset() {
  if(g_bot == nullptr) return;
  g_bot->stopAndWait();
  Board board(g_boardSize, g_boardSize);
  BoardHistory hist(board, P_BLACK, g_bot->getRootHist().rules);
  g_bot->setPosition(P_BLACK, board, hist);
  g_curMoves.clear();
  g_lastTarget.clear();
  g_curToPlay = P_BLACK;
}

void kg_set_handicap(int h) {
  if(h < 0) h = 0;
  if(h > 100) h = 100;
  g_handicap = h;
}

void kg_set_ponder_time(double sec) {
  if(!(sec > 0.2)) sec = 5.0;
  if(sec > 120.0) sec = 120.0;
  g_ponderSeconds = sec;
  if(g_bot != nullptr) {
    if(Search* search = const_cast<Search*>(g_bot->getSearch())) {
      search->searchParams.maxTimePondering = g_ponderSeconds;
      search->searchParams.maxPlayoutsPondering = std::min<int64_t>(webPlayoutBudget(g_ponderSeconds), WEB_MAX_PLAYOUTS);
    }
  }
}

void kg_set_candidate_range(int r) {
  if(r < 0) r = 0;
  if(r > 5) r = 5;
  g_candidateRange = r;
}

void kg_set_max_nodes(double nodes) {
  if(!(nodes > 0)) { g_maxNodes = 0; return; }
  if(nodes > (double)WEB_MAX_PLAYOUTS) nodes = (double)WEB_MAX_PLAYOUTS;
  g_maxNodes = (int64_t)(nodes + 0.5);
}

void kg_set_max_depth(int depth) {
  if(depth < 0) depth = 0;
  if(depth > 64) depth = 64;
  g_maxDepth = depth;
}

void kg_stop_search() {
  if(g_bot != nullptr) g_bot->stopWithoutWait();
}

void kg_ponder() {
  if(g_bot == nullptr) return;
  if(Search* search = const_cast<Search*>(g_bot->getSearch())) {
    search->searchParams.maxTimePondering = g_ponderSeconds;
    search->searchParams.maxPlayoutsPondering = std::min<int64_t>(webPlayoutBudget(g_ponderSeconds), WEB_MAX_PLAYOUTS);
  }
  g_bot->ponder();
}

static string buildRealtimeJson(const Search* search, const Board& rootBoard, Player p) {
  ReportedSearchValues rv;
  bool have = search && search->getRootValues(rv);
  int64_t visits = search ? search->getRootVisits() : 0;
  vector<AnalysisData> ad;
  if(search) search->getAnalysisData(ad, 10, false, 6, false);
  ostringstream o; o << std::setprecision(6);
  o << "{\"running\":true,\"visits\":" << visits
    << ",\"win\":" << (have ? rv.winValue : 0.5)
    << ",\"winLoss\":" << (have ? rv.winLossValue : 0.0)
    << ",\"candidates\":[";
  bool first = true;
  for(const auto& d: ad) {
    if(d.move == Board::NULL_LOC) continue;
    if(!first) o << ","; first = false;
    o << "{\"move\":\"" << Location::toString(d.move, rootBoard)
      << "\",\"visits\":" << d.numVisits
      << ",\"policy\":" << std::fixed << std::setprecision(6) << d.policyPrior
      << ",\"winLoss\":" << d.winLossValue << "}";
  }
  o << "]}";
  return o.str();
}

static string buildGenMoveFinal(const Loc move) {
  const Search* search = g_bot->getSearch();
  int64_t rootVisits = search ? search->getRootVisits() : 0;
  int64_t newVisits = search ? search->getLastSearchNumPlayouts() : 0;
  ReportedSearchValues values;
  bool haveValues = search && search->getRootValues(values);
  string coord = move == Board::NULL_LOC ? "PASS" : Location::toString(move, g_bot->getRootBoard());
  ostringstream gm; gm << std::setprecision(6);
  gm << "{\"running\":false,\"move\":\"" << coord << "\",\"visits\":" << newVisits
     << ",\"rootVisits\":" << rootVisits << ",\"newVisits\":" << newVisits
     << ",\"basicRule\":" << g_basicRule
     << ",\"openingProtocol\":" << g_openingProtocol
     << ",\"maxDepth\":" << g_maxDepth
     << ",\"win\":" << (haveValues ? values.winValue : 0.0)
     << ",\"loss\":" << (haveValues ? values.lossValue : 0.0)
     << ",\"noResult\":" << (haveValues ? values.noResultValue : 0.0)
     << ",\"pv\":[";
  vector<AnalysisData> gmAnalysis;
  if(search) search->getAnalysisData(gmAnalysis, 1, false, 10, false);
  bool first = true;
  if(!gmAnalysis.empty() && move != Board::NULL_LOC) {
    for(Loc l: gmAnalysis[0].pv) {
      if(l == Board::NULL_LOC) continue;
      if(!first) gm << ","; first = false;
      gm << "\"" << Location::toString(l, g_bot->getRootBoard()) << "\"";
    }
  }
  if(first) gm << "\"" << coord << "\"";
  gm << "]}";
  return gm.str();
}

const char* kg_genmove_async(const char* movesCsv, int pla, double seconds, int applyMove) {
  try {
    if(g_bot == nullptr) return "{\"running\":false,\"error\":\"not initialized\"}";
    g_bot->stopAndWait();
    g_asyncDone.store(false); g_asyncMove.store(-1); g_asyncApply.store(applyMove ? 1 : 0);
    g_asyncError.store(false); g_asyncErrorText.clear(); g_asyncApplied = false;
    string moves = movesCsv ? movesCsv : "";
    vector<ReplayMove> target;
    for(const string& raw: split(moves, ',')) {
      if(raw.empty()) continue;
      ReplayMove rm = parseReplayMove(raw, g_boardSize);
      if(rm.loc == Board::NULL_LOC) continue;
      target.push_back(rm);
    }
    string replayError;
    if(!preparePosition(target, replayError)) {
      g_asyncError.store(true); g_asyncErrorText = replayError;
      return "{\"running\":false,\"error\":\"position error\"}";
    }
    Player p = g_curToPlay; g_asyncPla = p;
    const double sec = seconds > 0 ? seconds : 3.0;
    if(Search* searchLimits = const_cast<Search*>(g_bot->getSearch())) {
      int64_t budget = webPlayoutBudget(sec);
      if(g_handicap > 0) {
        double factor = std::pow(1.0 - (double)g_handicap / 100.0, 1.6);
        if(factor < 0.006) factor = 0.006;
        budget = std::max<int64_t>(40, (int64_t)(budget * factor));
      }
      searchLimits->searchParams.maxPlayouts = budget;
      double temp = g_handicap <= 0 ? 0.0 : (1.0 + (double)g_handicap / 25.0);
      searchLimits->searchParams.chosenMoveTemperature = temp;
      searchLimits->searchParams.chosenMoveTemperatureEarly = temp;
    }
    { std::lock_guard<std::mutex> lk(g_rtMutex); g_rtJson = "{\"running\":true,\"visits\":0,\"win\":0.5,\"winLoss\":0,\"candidates\":[]}"; }
    TimeControls tc = TimeControls::fischerCappedTime(sec + 1.0, sec, sec + 1.0, sec + 1.0);
    g_bot->genMoveAsyncAnalyze(p, 1, tc, 1.0,
      [](Loc loc, int searchId) { (void)searchId; g_asyncMove.store((int)loc, std::memory_order_release); g_asyncDone.store(true, std::memory_order_release); },
      0.18, 0.12,
      [](const Search* s) {
        try {
          string js = buildRealtimeJson(s, g_bot->getRootBoard(), g_curToPlay);
          std::lock_guard<std::mutex> lk(g_rtMutex); g_rtJson = std::move(js);
        } catch(...) {}
      });
    return "{\"running\":true}";
  } catch(const std::exception& e) {
    g_asyncError.store(true); g_asyncErrorText = e.what(); return "{\"running\":false,\"error\":\"start failed\"}";
  } catch(...) {
    g_asyncError.store(true); g_asyncErrorText = "start failed"; return "{\"running\":false,\"error\":\"start failed\"}";
  }
}

const char* kg_genmove_status() {
  try {
    if(g_asyncError.load()) {
      string err = "{\"running\":false,\"error\":\"" + g_asyncErrorText + "\"}";
      snprintf(g_result, sizeof(g_result), "%s", err.c_str()); return g_result;
    }
    if(g_asyncDone.load(std::memory_order_acquire)) {
      Loc move = (Loc)g_asyncMove.load(std::memory_order_acquire);
      string out = buildGenMoveFinal(move);
      snprintf(g_result, sizeof(g_result), "%s", out.c_str());
      if(g_asyncApply.load() && !g_asyncApplied && move != Board::NULL_LOC) {
        g_asyncApplied = true;
        Player p = g_bot->getRootPla();
        if(g_bot->makeMove(move, p)) {
          g_curMoves.push_back(move);
          g_lastTarget.push_back({move, p, true});
          g_curToPlay = getOpp(p);
        }
      }
      return g_result;
    }
    { std::lock_guard<std::mutex> lk(g_rtMutex); snprintf(g_result, sizeof(g_result), "%s", g_rtJson.c_str()); }
    return g_result;
  } catch(const std::exception& e) {
    snprintf(g_result, sizeof(g_result), "{\"running\":false,\"error\":\"%s\"}", e.what()); return g_result;
  } catch(...) {
    snprintf(g_result, sizeof(g_result), "{\"running\":false,\"error\":\"status failed\"}"); return g_result;
  }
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
    if(!preparePosition(target, replayError)) {
      snprintf(g_result, sizeof(g_result), "{\"error\":\"%s\"}", replayError.c_str());
      return g_result;
    }
    Player p = g_curToPlay;
    const double sec = seconds > 0 ? seconds : 3.0;
    if(Search* searchLimits = const_cast<Search*>(g_bot->getSearch())) {
      int64_t budget = webPlayoutBudget(sec);
      if(g_handicap > 0) {
        double factor = std::pow(1.0 - (double)g_handicap / 100.0, 1.6);
        if(factor < 0.006) factor = 0.006;
        budget = std::max<int64_t>(40, (int64_t)(budget * factor));
      }
      searchLimits->searchParams.maxPlayouts = budget;
      double temp = g_handicap <= 0 ? 0.0 : (1.0 + (double)g_handicap / 25.0);
      searchLimits->searchParams.chosenMoveTemperature = temp;
      searchLimits->searchParams.chosenMoveTemperatureEarly = temp;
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
    ostringstream gm;
    gm << std::setprecision(6);
    gm << "{\"move\":\"" << coord << "\",\"visits\":" << newVisits
       << ",\"rootVisits\":" << rootVisits << ",\"newVisits\":" << newVisits
       << ",\"basicRule\":" << g_basicRule
       << ",\"openingProtocol\":" << g_openingProtocol
       << ",\"maxDepth\":" << g_maxDepth
       << ",\"win\":" << (haveValues ? values.winValue : 0.0)
       << ",\"loss\":" << (haveValues ? values.lossValue : 0.0)
       << ",\"noResult\":" << (haveValues ? values.noResultValue : 0.0)
       << ",\"pv\":[";
    vector<AnalysisData> gmAnalysis;
    if(search) search->getAnalysisData(gmAnalysis, 1, false, 10, false);
    bool gmFirst = true;
    if(!gmAnalysis.empty()) {
      for(Loc l: gmAnalysis[0].pv) {
        if(l == Board::NULL_LOC) continue;
        if(!gmFirst) gm << ",";
        gmFirst = false;
        gm << "\"" << Location::toString(l, g_bot->getRootBoard()) << "\"";
      }
    }
    if(gmFirst) gm << "\"" << coord << "\"";
    gm << "]}";
    string gmOut = gm.str();
    snprintf(g_result, sizeof(g_result), "%s", gmOut.c_str());
    if(applyMove && move != Board::NULL_LOC) {
      if(g_bot->makeMove(move, p)) {
        g_curMoves.push_back(move);
        g_lastTarget.push_back({move, p, true});
        g_curToPlay = getOpp(p);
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

static void evalVcfSide(const Board& board, const Rules& rules, Player side, int& outRes, int& outSteps) {
  outRes = 2; outSteps = 0;
  try {
    VCFsolver solver(rules);
    uint8_t r = 2;
    uint16_t loc = 0;
    solver.solve(board, (uint8_t)side, r, loc);
    outRes = (int)r;
    if(r == 1 && solver.bestmovenum < 9999) {
      int stones = 0;
      for(int yy = 0; yy < board.y_size; yy++) for(int xx = 0; xx < board.x_size; xx++) {
        if(board.colors[(xx + 1) + (yy + 1) * (board.x_size + 1)] == (int)side) stones++;
      }
      const int moves = solver.bestmovenum - stones;
      if(moves >= 1) outSteps = 2 * moves - 1;
      if(outSteps > 99) outSteps = 99;
    }
  } catch(...) { outRes = 3; outSteps = 0; }
}

static const char* buildAnalyzeJson(int analyzeCount) {
  const Search* search = g_bot->getSearch();
  const Board& rootBoard = g_bot->getRootBoard();
  Player p = g_curToPlay;
  ReportedSearchValues rootValues;
  bool haveRootValues = search != nullptr && search->getRootValues(rootValues);
  int64_t rootVisits = search != nullptr ? search->getRootVisits() : 0;
  vector<AnalysisData> analysis;
  if(search != nullptr) search->getAnalysisData(analysis, analyzeCount, false, 10, false);
  int vcfResult = 2, vcfSteps = 0, oppVcfResult = 2, oppVcfSteps = 0;
  evalVcfSide(rootBoard, g_bot->getRootHist().rules, p, vcfResult, vcfSteps);
  evalVcfSide(rootBoard, g_bot->getRootHist().rules, getOpp(p), oppVcfResult, oppVcfSteps);
  int want = analyzeCount;
  ostringstream out;
  out << std::setprecision(6);
  out << "{\"win\":" << (haveRootValues ? rootValues.winValue : 0.0)
      << ",\"loss\":" << (haveRootValues ? rootValues.lossValue : 0.0)
      << ",\"winLoss\":" << (haveRootValues ? rootValues.winLossValue : 0.0)
      << ",\"visits\":" << rootVisits
      << ",\"openingProtocol\":" << g_openingProtocol
      << ",\"maxDepth\":" << g_maxDepth
      << ",\"vcfResult\":" << vcfResult
      << ",\"vcfSteps\":" << vcfSteps
      << ",\"vcfOppResult\":" << oppVcfResult
      << ",\"vcfOppSteps\":" << oppVcfSteps
      << ",\"candidates\":[";
  bool first = true;
  for(const AnalysisData& data: analysis) {
    if(want <= 0) break;
    if(data.move == Board::NULL_LOC) continue;
    if(!first) out << ",";
    first = false;
    string coord = Location::toString(data.move, rootBoard);
    out << "{\"move\":\"" << coord << "\",\"visits\":" << data.numVisits
        << ",\"policy\":" << std::fixed << std::setprecision(6) << data.policyPrior
        << ",\"winLoss\":" << std::fixed << std::setprecision(6) << data.winLossValue
        << ",\"pv\":[";
    bool pf = true;
    if(data.pv.empty()) {
      out << "\"" << coord << "\"";
    } else {
      int pvd = 0;
      for(Loc l: data.pv) {
        if(l == Board::NULL_LOC) continue;
        if(pvd++ >= 12) break;
        if(!pf) out << ",";
        pf = false;
        out << "\"" << Location::toString(l, rootBoard) << "\"";
      }
    }
    out << "]}";
    --want;
  }
  out << "]}";
  g_analyzeResult = out.str();
  return g_analyzeResult.c_str();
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
    if(!preparePosition(target, error)) {
      g_analyzeResult = "{\"error\":\"" + error + "\"}";
      return g_analyzeResult.c_str();
    }
    Player p = g_curToPlay;
    int analyzeCount = count;
    if(analyzeCount < 1) analyzeCount = 1;
    if(analyzeCount > 16) analyzeCount = 16;
    const double sec = seconds > 0 ? seconds : 3.0;
    if(Search* searchLimits = const_cast<Search*>(g_bot->getSearch())) {
      searchLimits->searchParams.maxPlayouts = webPlayoutBudget(sec);
    }
    TimeControls tc = TimeControls::fischerCappedTime(sec + 1.0, sec, sec + 1.0, sec + 1.0);
    g_bot->genMoveSynchronous(p, tc, 1.0);
    return buildAnalyzeJson(analyzeCount);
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

const char* kg_analyze_continue(double seconds, int count) {
  try {
    if(g_bot == nullptr) {
      g_analyzeResult = "{\"error\":\"not initialized\"}";
      return g_analyzeResult.c_str();
    }
    g_bot->stopAndWait();
    applySearchDepth();
    int analyzeCount = count;
    if(analyzeCount < 1) analyzeCount = 1;
    if(analyzeCount > 16) analyzeCount = 16;
    const double sec = seconds > 0 ? seconds : 1.0;
    if(Search* searchLimits = const_cast<Search*>(g_bot->getSearch())) {
      searchLimits->searchParams.maxPlayouts = webPlayoutBudget(sec);
    }
    TimeControls tc = TimeControls::fischerCappedTime(sec + 1.0, sec, sec + 1.0, sec + 1.0);
    g_bot->genMoveSynchronous(g_curToPlay, tc, 1.0);
    return buildAnalyzeJson(analyzeCount);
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
