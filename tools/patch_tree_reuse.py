import pathlib

p = pathlib.Path('cpp/wasm_bridge.cpp')
s = p.read_text()

old_state = '''static int g_boardSize = 15;
static string g_lastError;'''
new_state = '''static int g_boardSize = 15;
static vector<Loc> g_curMoves;
static Player g_curToPlay = P_BLACK;
static string g_lastError;'''
assert old_state in s
s = s.replace(old_state, new_state, 1)

old = '''    Board board(g_boardSize, g_boardSize);
    BoardHistory hist(board, P_BLACK, g_bot->getRootHist().rules);
    g_bot->setPosition(P_BLACK, board, hist);
    Player toPlay = P_BLACK;
    string moves = movesCsv ? movesCsv : "";
    for(const string& raw: split(moves, ',')) {
      if(raw.empty()) continue;
      Loc loc = parseCoord(raw, g_boardSize);
      if(loc == Board::NULL_LOC) continue;
      if(!g_bot->makeMove(loc, toPlay)) {
        snprintf(g_result, sizeof(g_result), "{\\"error\\":\\"illegal move %s\\"}", raw.c_str());
        return g_result;
      }
      toPlay = toPlay == P_BLACK ? P_WHITE : P_BLACK;
    }
    Player p = pla == 2 ? P_WHITE : P_BLACK;
    if(p != toPlay) { /* history already includes moves, player is toPlay */ p = toPlay; }'''

new = '''    string moves = movesCsv ? movesCsv : "";
    vector<Loc> target;
    for(const string& raw: split(moves, ',')) {
      if(raw.empty()) continue;
      Loc loc = parseCoord(raw, g_boardSize);
      if(loc == Board::NULL_LOC) continue;
      target.push_back(loc);
    }
    (void)pla;
    size_t common = 0;
    while(common < g_curMoves.size() && common < target.size() && g_curMoves[common] == target[common]) common++;
    if(common < g_curMoves.size()) {
      Board board(g_boardSize, g_boardSize);
      BoardHistory hist(board, P_BLACK, g_bot->getRootHist().rules);
      g_bot->setPosition(P_BLACK, board, hist);
      g_curMoves.clear();
      g_curToPlay = P_BLACK;
    }
    for(size_t i=g_curMoves.size(); i<target.size(); i++) {
      if(!g_bot->makeMove(target[i], g_curToPlay)) {
        snprintf(g_result, sizeof(g_result), "{\\"error\\":\\"illegal move\\"}");
        return g_result;
      }
      g_curMoves.push_back(target[i]);
      g_curToPlay = g_curToPlay == P_BLACK ? P_WHITE : P_BLACK;
    }
    Player p = g_curToPlay;'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('string coord = Location::toString(move, board);', 'string coord = Location::toString(move, g_bot->getRootBoard());', 1)
p.write_text(s)
print('tree reuse patch applied')
