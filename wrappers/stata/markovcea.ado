*! version 0.1.0  29dec2026
*! Zero-dependency Stata wrapper for the pure-Rust `markovcea` CLI (markovcea-cli).
*!
*! Calls the compiled `markovcea` executable via temporary RFC-4180 CSV + `shell`,
*! parses the resulting JSON in pure Mata (zero SSC packages, zero external tools),
*! and stores full CEA/CEAC/EVPI/EVPPI results into BOTH `e()` and `r()` scalars,
*! macros, and matrices.
*!
*! Usage (matched-draw PSA variables in memory):
*!   markovcea [if] [in], costs(varlist) qalys(varlist) [params(varlist) ///
*!       wtp(numlist >=0) threads(integer 0) seed(string) bin(string) keepjson(string)]
*!
*! Usage (existing CSV file or built-in 5-state oncology Markov model):
*!   markovcea, input("psa.csv") [wtp(numlist >=0) threads(integer 0) ...]
*!   markovcea, model [draws(integer 10000) microsim(integer 0) wtp(numlist >=0) ...]

program define markovcea, eclass
    version 15.0

    syntax [if] [in] [, ///
        Costs(varlist numeric) ///
        Qalys(varlist numeric) ///
        Params(varlist numeric) ///
        Input(string) ///
        Model ///
        Wtp(numlist >=0) ///
        Draws(integer 0) ///
        Microsim(integer 0) ///
        Threads(integer 0) ///
        Seed(string) ///
        Bin(string) ///
        Keepjson(string) ///
    ]

    * Validate invocation mode
    local has_vars = ("`costs'" != "" | "`qalys'" != "")
    local has_input = (`"`input'"' != "")
    local has_model = ("`model'" != "")

    if (`has_vars' + `has_input' + `has_model') == 0 {
        display as error "markovcea: specify costs() and qalys(), input(csv), or model"
        exit 198
    }
    if (`has_vars' + `has_input' + `has_model') > 1 {
        display as error "markovcea: costs()/qalys(), input(), and model are mutually exclusive"
        exit 198
    }
    if `has_vars' {
        if "`costs'" == "" | "`qalys'" == "" {
            display as error "markovcea: both costs() and qalys() must be specified together"
            exit 198
        }
        local n_c : word count `costs'
        local n_q : word count `qalys'
        if `n_c' < 2 {
            display as error "markovcea: costs() requires at least 2 strategy variables"
            exit 198
        }
        if `n_c' != `n_q' {
            display as error "markovcea: costs() (`n_c' vars) and qalys() (`n_q' vars) must have equal counts"
            exit 198
        }
    }
    if `threads' < 0 {
        display as error "markovcea: threads() must be >= 0"
        exit 198
    }
    if `draws' < 0 {
        display as error "markovcea: draws() must be >= 0"
        exit 198
    }
    if `microsim' < 0 {
        display as error "markovcea: microsim() must be >= 0"
        exit 198
    }
    if "`seed'" == "" {
        local seed "20261228"
    }
    else if !regexm("`seed'", "^[0-9]+$") {
        display as error "markovcea: seed() must be a non-negative integer"
        exit 198
    }

    * Resolve compiled markovcea binary
    _markovcea_find_bin, bin(`"`bin'"')
    local binpath `"`r(binpath)'"'

    * Format WTP grid
    if "`wtp'" == "" {
        local wtp "0 50000 100000 150000 200000"
    }
    local wtp_csv ""
    foreach w of local wtp {
        if "`wtp_csv'" == "" {
            local wtp_csv "`w'"
        }
        else {
            local wtp_csv "`wtp_csv',`w'"
        }
    }

    * Prepare temporary files (automatically cleaned up by Stata on exit)
    tempfile tmpcsv tmpjson tmpout tmperr

    local user_snames ""
    local user_pnames ""
    local cli_input_arg ""

    if `has_vars' {
        marksample touse
        markout `touse' `costs' `qalys' `params'
        quietly count if `touse'
        local n_obs = r(N)
        if `n_obs' < 2 {
            display as error "markovcea: require at least 2 non-missing PSA draws, found `n_obs'"
            exit 2000
        }
        local user_snames "`costs'"
        local user_pnames "`params'"
        mata: _markovcea_write_psa_csv("`tmpcsv'", "`costs'", "`qalys'", "`params'", "`touse'")
        local cli_input_arg `"--input "`tmpcsv'""'
    }
    else if `has_input' {
        capture confirm file `"`input'"'
        if _rc != 0 {
            display as error `"markovcea: input CSV not found: `input'"'
            exit 601
        }
        local cli_input_arg `"--input "`input'""'
    }

    local cli_extra ""
    if `draws' > 0 {
        local cli_extra `"`cli_extra' --draws `draws'"'
    }
    if `microsim' > 0 {
        local cli_extra `"`cli_extra' --microsim `microsim'"'
    }

    * Execute compiled Rust binary via Stata `shell`
    if "`c(os)'" == "Windows" {
        quietly shell `""`binpath'" estimate `cli_input_arg' `cli_extra' --wtp `wtp_csv' --threads `threads' --seed `seed' --output "`tmpjson'" > "`tmpout'" 2> "`tmperr'""'
    }
    else {
        quietly shell "`binpath'" estimate `cli_input_arg' `cli_extra' --wtp `wtp_csv' --threads `threads' --seed `seed' --output "`tmpjson'" > "`tmpout'" 2> "`tmperr'"
    }

    * Verify JSON output exists and is non-empty; otherwise report Rust stderr
    local json_ok = 0
    capture confirm file `"`tmpjson'"'
    if _rc == 0 {
        mata: _markovcea_check_nonempty("`tmpjson'")
        local json_ok = real("`__mcea_nonempty'")
    }
    if `json_ok' == 0 {
        display as error "markovcea: Rust CLI execution failed."
        capture confirm file `"`tmperr'"'
        if _rc == 0 {
            mata: _markovcea_print_file("`tmperr'")
        }
        exit 198
    }

    if `"`keepjson'"' != "" {
        quietly copy `"`tmpjson'"' `"`keepjson'"', replace
    }

    * Parse JSON in pure Mata and populate temporary Stata matrices + local macros
    tempname m_frontier m_nmb m_ceac m_evpi m_evppi
    local has_evppi = 0

    mata: _markovcea_parse_and_extract( ///
        "`tmpjson'", "`m_frontier'", "`m_nmb'", "`m_ceac'", "`m_evpi'", "`m_evppi'", ///
        "`user_snames'", "`user_pnames'")

    * Post results to e()
    ereturn clear
    ereturn scalar N            = real("`__mcea_n_draws'")
    ereturn scalar n_draws      = real("`__mcea_n_draws'")
    ereturn scalar n_strategies = real("`__mcea_n_strategies'")
    ereturn scalar n_parameters = real("`__mcea_n_parameters'")
    ereturn scalar n_wtp        = real("`__mcea_n_wtp'")
    ereturn scalar n_frontier   = real("`__mcea_n_frontier'")
    ereturn scalar threads      = real("`__mcea_threads'")
    ereturn scalar elapsed_ms   = real("`__mcea_elapsed_ms'")
    ereturn scalar wtp_ref      = real("`__mcea_wtp_ref'")
    ereturn scalar opt_strategy = real("`__mcea_opt_strategy'")
    ereturn scalar ceaf_ref     = real("`__mcea_ceaf_ref'")
    ereturn scalar evpi_ref     = real("`__mcea_evpi_ref'")
    ereturn scalar evpi_mcse_ref = real("`__mcea_evpi_mcse_ref'")

    if "`__mcea_has_evppi'" == "1" {
        ereturn scalar evppi_gam_ref       = real("`__mcea_evppi_gam_ref'")
        ereturn scalar evppi_gam_ratio_ref = real("`__mcea_evppi_gam_ratio_ref'")
        ereturn scalar evppi_poly_ref       = real("`__mcea_evppi_poly_ref'")
        ereturn scalar evppi_poly_ratio_ref = real("`__mcea_evppi_poly_ratio_ref'")
    }
    if "`__mcea_has_100k'" == "1" {
        ereturn scalar opt_strategy_100k = real("`__mcea_opt_100k'")
        ereturn scalar ceaf_100k         = real("`__mcea_ceaf_100k'")
        ereturn scalar evpi_100k         = real("`__mcea_evpi_100k'")
        ereturn scalar evpi_mcse_100k    = real("`__mcea_evpi_mcse_100k'")
        if "`__mcea_has_evppi'" == "1" {
            ereturn scalar evppi_gam_100k  = real("`__mcea_evppi_gam_100k'")
            ereturn scalar evppi_poly_100k = real("`__mcea_evppi_poly_100k'")
        }
    }

    ereturn matrix frontier = `m_frontier', copy
    ereturn matrix nmb      = `m_nmb', copy
    ereturn matrix ceac     = `m_ceac', copy
    ereturn matrix evpi     = `m_evpi', copy
    if "`__mcea_has_evppi'" == "1" {
        ereturn matrix evppi = `m_evppi', copy
    }

    ereturn local cmd            "markovcea"
    ereturn local input_mode     "`__mcea_input_mode'"
    ereturn local binary         `"`binpath'"'
    ereturn local wtp_grid       "`wtp'"
    ereturn local strategy_names "`__mcea_strategy_names'"
    ereturn local param_names    "`__mcea_param_names'"

    * Mirror scalars, macros, and matrices into r() via internal rclass helper
    * (in Stata, calling an rclass subroutine preserves all e() results)
    local r_extra ""
    if "`__mcea_has_evppi'" == "1" {
        local r_extra `"`r_extra' evppi_gam_ref(`__mcea_evppi_gam_ref') evppi_gam_ratio_ref(`__mcea_evppi_gam_ratio_ref') evppi_poly_ref(`__mcea_evppi_poly_ref') evppi_poly_ratio_ref(`__mcea_evppi_poly_ratio_ref')"'
    }
    if "`__mcea_has_100k'" == "1" {
        local r_extra `"`r_extra' opt_100k(`__mcea_opt_100k') ceaf_100k(`__mcea_ceaf_100k') evpi_100k(`__mcea_evpi_100k') evpi_mcse_100k(`__mcea_evpi_mcse_100k')"'
        if "`__mcea_has_evppi'" == "1" {
            local r_extra `"`r_extra' evppi_gam_100k(`__mcea_evppi_gam_100k') evppi_poly_100k(`__mcea_evppi_poly_100k')"'
        }
    }
    if "`__mcea_param_names'" != "" {
        local r_extra `"`r_extra' param_names("`__mcea_param_names'")"'
    }

    _markovcea_mirror_r, ///
        m_frontier(`m_frontier') m_nmb(`m_nmb') m_ceac(`m_ceac') m_evpi(`m_evpi') ///
        m_evppi(`m_evppi') has_evppi(`__mcea_has_evppi') has_100k(`__mcea_has_100k') ///
        n_draws(`__mcea_n_draws') n_strategies(`__mcea_n_strategies') ///
        n_parameters(`__mcea_n_parameters') n_wtp(`__mcea_n_wtp') ///
        n_frontier(`__mcea_n_frontier') threads(`__mcea_threads') ///
        elapsed_ms(`__mcea_elapsed_ms') wtp_ref(`__mcea_wtp_ref') ///
        opt_strategy(`__mcea_opt_strategy') ceaf_ref(`__mcea_ceaf_ref') ///
        evpi_ref(`__mcea_evpi_ref') evpi_mcse_ref(`__mcea_evpi_mcse_ref') ///
        input_mode("`__mcea_input_mode'") binary(`"`binpath'"') ///
        wtp_grid("`wtp'") strategy_names("`__mcea_strategy_names'") ///
        `r_extra'

    * Print concise Stata-native summary table
    display as text ""
    display as text "{hline 76}"
    display as text " markovcea (" as result "`e(input_mode)'" as text ") | " ///
        "draws=" as result %9.0fc e(n_draws) as text " | " ///
        "strategies=" as result e(n_strategies) as text " | " ///
        "params=" as result e(n_parameters) as text " | " ///
        "elapsed=" as result %6.2f e(elapsed_ms) as text " ms"
    display as text "{hline 76}"
    display as text " Efficiency Frontier (status: 0=undominated, 1=strictly_dom, 2=extendedly_dom):"
    matlist e(frontier), format(%12.4g) border(rows)
    display as text ""
    display as text " Reference WTP = " as result %10.0fc e(wtp_ref) ///
        as text " | Optimal = " as result e(opt_strategy) ///
        as text " | CEAF = " as result %6.4f e(ceaf_ref) ///
        as text " | EVPI = " as result %10.2fc e(evpi_ref) ///
        as text " (MCSE " as result %8.2fc e(evpi_mcse_ref) as text ")"
    if "`__mcea_has_evppi'" == "1" {
        display as text " SOB (2014) EVPPI @ ref WTP | GAM = " ///
            as result %10.2fc e(evppi_gam_ref) ///
            as text " | Poly(deg 3) = " as result %10.2fc e(evppi_poly_ref)
    }
    display as text "{hline 76}"
end

program define _markovcea_find_bin, rclass
    version 15.0
    syntax [, Bin(string)]

    local is_win = ("`c(os)'" == "Windows")
    local exe "markovcea"
    if `is_win' {
        local exe "markovcea.exe"
    }

    * 1. Explicit bin() option
    if `"`bin'"' != "" {
        capture confirm file `"`bin'"'
        if _rc == 0 {
            return local binpath `"`bin'"'
            exit
        }
        display as error `"markovcea: explicit bin() not found: `bin'"'
        exit 601
    }

    * 2. MARKOVCEA_BIN environment variable
    local env_bin : environment MARKOVCEA_BIN
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local binpath `"`env_bin'"'
            exit
        }
        display as error `"markovcea: MARKOVCEA_BIN is set but file not found: `env_bin'"'
        exit 601
    }

    * 3. CARGO_TARGET_DIR release build
    local cargo_dir : environment CARGO_TARGET_DIR
    if `"`cargo_dir'"' != "" {
        local cand `"`cargo_dir'/release/`exe'"'
        capture confirm file `"`cand'"'
        if _rc == 0 {
            return local binpath `"`cand'"'
            exit
        }
    }

    * 4. Repo-relative target/release from markovcea.ado location or cwd
    local ado_root ""
    capture quietly findfile markovcea.ado
    if _rc == 0 {
        local ado_file `"`r(fn)'"'
        mata: st_local("ado_root", _markovcea_parent_dir(_markovcea_parent_dir(_markovcea_parent_dir(st_local("ado_file")))))
        if `"`ado_root'"' != "" {
            local cand `"`ado_root'/target/release/`exe'"'
            capture confirm file `"`cand'"'
            if _rc == 0 {
                return local binpath `"`cand'"'
                exit
            }
        }
    }

    local cand `"target/release/`exe'"'
    capture confirm file `"`cand'"'
    if _rc == 0 {
        return local binpath `"`c(pwd)'/`cand'"'
        exit
    }

    * 5. PATH lookup via `which` / `where`
    tempfile whichout
    foreach nm in markovcea markovcea-cli {
        if `is_win' {
            quietly shell where `nm' > "`whichout'" 2> NUL
        }
        else {
            quietly shell command -v `nm' > "`whichout'" 2> /dev/null
        }
        local found_path ""
        capture confirm file `"`whichout'"'
        if _rc == 0 {
            mata: _markovcea_read_first_line("`whichout'", "found_path")
        }
        if `"`found_path'"' != "" {
            capture confirm file `"`found_path'"'
            if _rc == 0 {
                return local binpath `"`found_path'"'
                exit
            }
        }
    }

    * 6. Debug build fallbacks
    if `"`cargo_dir'"' != "" {
        local cand `"`cargo_dir'/debug/`exe'"'
        capture confirm file `"`cand'"'
        if _rc == 0 {
            return local binpath `"`cand'"'
            exit
        }
    }
    if `"`ado_root'"' != "" {
        local cand `"`ado_root'/target/debug/`exe'"'
        capture confirm file `"`cand'"'
        if _rc == 0 {
            return local binpath `"`cand'"'
            exit
        }
    }
    local cand `"target/debug/`exe'"'
    capture confirm file `"`cand'"'
    if _rc == 0 {
        return local binpath `"`c(pwd)'/`cand'"'
        exit
    }

    display as error "markovcea: compiled binary not found. Run 'cargo build --release' or pass bin(/path/to/markovcea) / set MARKOVCEA_BIN."
    exit 601
end

program define _markovcea_mirror_r, rclass
    version 15.0
    syntax , ///
        m_frontier(name) m_nmb(name) m_ceac(name) m_evpi(name) m_evppi(name) ///
        has_evppi(string) has_100k(string) ///
        n_draws(string) n_strategies(string) n_parameters(string) ///
        n_wtp(string) n_frontier(string) threads(string) elapsed_ms(string) ///
        wtp_ref(string) opt_strategy(string) ceaf_ref(string) ///
        evpi_ref(string) evpi_mcse_ref(string) ///
        [ evppi_gam_ref(string) evppi_gam_ratio_ref(string) ///
          evppi_poly_ref(string) evppi_poly_ratio_ref(string) ///
          opt_100k(string) ceaf_100k(string) evpi_100k(string) evpi_mcse_100k(string) ///
          evppi_gam_100k(string) evppi_poly_100k(string) ///
          input_mode(string) binary(string) wtp_grid(string) ///
          strategy_names(string) param_names(string) ]

    return scalar N             = real("`n_draws'")
    return scalar n_draws       = real("`n_draws'")
    return scalar n_strategies  = real("`n_strategies'")
    return scalar n_parameters  = real("`n_parameters'")
    return scalar n_wtp         = real("`n_wtp'")
    return scalar n_frontier    = real("`n_frontier'")
    return scalar threads       = real("`threads'")
    return scalar elapsed_ms    = real("`elapsed_ms'")
    return scalar wtp_ref       = real("`wtp_ref'")
    return scalar opt_strategy  = real("`opt_strategy'")
    return scalar ceaf_ref      = real("`ceaf_ref'")
    return scalar evpi_ref      = real("`evpi_ref'")
    return scalar evpi_mcse_ref = real("`evpi_mcse_ref'")

    if "`has_evppi'" == "1" {
        return scalar evppi_gam_ref        = real("`evppi_gam_ref'")
        return scalar evppi_gam_ratio_ref  = real("`evppi_gam_ratio_ref'")
        return scalar evppi_poly_ref       = real("`evppi_poly_ref'")
        return scalar evppi_poly_ratio_ref = real("`evppi_poly_ratio_ref'")
    }
    if "`has_100k'" == "1" {
        return scalar opt_strategy_100k = real("`opt_100k'")
        return scalar ceaf_100k         = real("`ceaf_100k'")
        return scalar evpi_100k         = real("`evpi_100k'")
        return scalar evpi_mcse_100k    = real("`evpi_mcse_100k'")
        if "`has_evppi'" == "1" {
            return scalar evppi_gam_100k  = real("`evppi_gam_100k'")
            return scalar evppi_poly_100k = real("`evppi_poly_100k'")
        }
    }

    return matrix frontier = `m_frontier', copy
    return matrix nmb      = `m_nmb', copy
    return matrix ceac     = `m_ceac', copy
    return matrix evpi     = `m_evpi', copy
    if "`has_evppi'" == "1" {
        return matrix evppi = `m_evppi', copy
    }

    return local cmd            "markovcea"
    return local input_mode     "`input_mode'"
    return local binary         `"`binary'"'
    return local wtp_grid       "`wtp_grid'"
    return local strategy_names "`strategy_names'"
    return local param_names    "`param_names'"
end

* ---------------------------------------------------------------------------
* Pure-Mata CSV writer, file helpers, and arena-indexed RFC 8259 JSON parser
* ---------------------------------------------------------------------------
mata:
mata set matastrict on

struct _mcea_jnode {
    real scalar kind            // 0=null, 1=bool, 2=num, 3=str, 4=array, 5=object
    real scalar num
    string scalar str
    string colvector keys
    real colvector children
}

struct _mcea_jparser {
    string scalar src
    real scalar len
    real scalar pos
    struct _mcea_jnode colvector nodes
    real scalar n_nodes
    real scalar cap
}

string scalar _markovcea_parent_dir(string scalar p)
{
    string scalar norm
    real scalar n, i
    norm = subinstr(p, "\", "/", .)
    n = strlen(norm)
    while (n > 1 && substr(norm, n, 1) == "/") {
        n--
    }
    norm = substr(norm, 1, n)
    for (i = n; i >= 1; i--) {
        if (substr(norm, i, 1) == "/") {
            if (i == 1) return("/")
            return(substr(norm, 1, i - 1))
        }
    }
    return("")
}

void _markovcea_read_first_line(string scalar path, string scalar local_name)
{
    real scalar fh
    string scalar line
    fh = _fopen(path, "r")
    if (fh < 0) {
        st_local(local_name, "")
        return
    }
    line = fget(fh)
    fclose(fh)
    if (line == J(0, 0, "")) {
        st_local(local_name, "")
    }
    else {
        st_local(local_name, strtrim(line))
    }
}

void _markovcea_check_nonempty(string scalar path)
{
    real scalar fh
    string scalar line
    fh = _fopen(path, "r")
    if (fh < 0) {
        st_local("__mcea_nonempty", "0")
        return
    }
    line = fget(fh)
    fclose(fh)
    if (line == J(0, 0, "") || strtrim(line) == "") {
        st_local("__mcea_nonempty", "0")
    }
    else {
        st_local("__mcea_nonempty", "1")
    }
}

void _markovcea_print_file(string scalar path)
{
    real scalar fh
    string scalar line
    fh = _fopen(path, "r")
    if (fh < 0) return
    while ((line = fget(fh)) != J(0, 0, "")) {
        printf("%s\n", line)
    }
    fclose(fh)
}

string scalar _markovcea_safe_param_header(string scalar raw, real scalar idx)
{
    string scalar clean, low
    clean = strtrim(raw)
    if (clean == "") clean = "theta_" + strofreal(idx - 1)
    low = strlower(clean)
    if (regexm(low, "^(cost_|cost_s|c_|c|qaly_|qaly_s|eff_|e_|q_|e)[0-9]+$") ||
        low == "draw" || low == "draw_id" || low == "iter" || low == "iteration" ||
        low == "sim" || low == "sim_id" || low == "id" || low == "row") {
        clean = "theta_" + clean
    }
    return(clean)
}

void _markovcea_write_psa_csv(
    string scalar path,
    string scalar costs_str,
    string scalar qalys_str,
    string scalar params_str,
    string scalar touse_var)
{
    string rowvector c_vars, q_vars, p_vars
    real matrix C, Q, P, M
    real scalar d_cnt, p_cnt, n, ncols, fh, i, j
    string scalar hdr, line, cell

    c_vars = tokens(costs_str)
    q_vars = tokens(qalys_str)
    p_vars = (strtrim(params_str) == "" ? J(1, 0, "") : tokens(params_str))

    d_cnt = cols(c_vars)
    p_cnt = cols(p_vars)

    C = st_data(., c_vars, touse_var)
    Q = st_data(., q_vars, touse_var)
    if (p_cnt > 0) {
        P = st_data(., p_vars, touse_var)
        M = (C, Q, P)
    }
    else {
        M = (C, Q)
    }

    n = rows(M)
    ncols = cols(M)

    hdr = ""
    for (j = 1; j <= d_cnt; j++) {
        if (hdr != "") hdr = hdr + ","
        hdr = hdr + "cost_" + strofreal(j - 1)
    }
    for (j = 1; j <= d_cnt; j++) {
        hdr = hdr + ",qaly_" + strofreal(j - 1)
    }
    for (j = 1; j <= p_cnt; j++) {
        hdr = hdr + "," + _markovcea_safe_param_header(p_vars[j], j)
    }

    fh = fopen(path, "w")
    fput(fh, hdr)
    for (i = 1; i <= n; i++) {
        line = ""
        for (j = 1; j <= ncols; j++) {
            cell = strtrim(strofreal(M[i, j], "%25.17g"))
            if (j == 1) line = cell
            else line = line + "," + cell
        }
        fput(fh, line)
    }
    fclose(fh)
}

real scalar _mcea_alloc_node(struct _mcea_jparser scalar p, real scalar kind)
{
    real scalar idx, new_cap
    struct _mcea_jnode colvector bigger
    if (p.n_nodes >= p.cap) {
        new_cap = (p.cap == 0 ? 256 : p.cap * 2)
        bigger = _mcea_jnode(new_cap, 1)
        if (p.n_nodes > 0) {
            bigger[1::p.n_nodes] = p.nodes[1::p.n_nodes]
        }
        p.nodes = bigger
        p.cap = new_cap
    }
    p.n_nodes = p.n_nodes + 1
    idx = p.n_nodes
    p.nodes[idx].kind = kind
    p.nodes[idx].num = .
    p.nodes[idx].str = ""
    p.nodes[idx].keys = J(0, 1, "")
    p.nodes[idx].children = J(0, 1, .)
    return(idx)
}

void _mcea_skip_ws(struct _mcea_jparser scalar p)
{
    string scalar ch
    while (p.pos <= p.len) {
        ch = substr(p.src, p.pos, 1)
        if (ch == " " || ch == char(9) || ch == char(10) || ch == char(13)) {
            p.pos = p.pos + 1
        }
        else {
            return
        }
    }
}

string scalar _mcea_parse_string_raw(struct _mcea_jparser scalar p)
{
    string scalar out, ch, nxt
    real scalar start
    if (substr(p.src, p.pos, 1) != char(34)) {
        _error(3498, "markovcea JSON parser: expected opening quote")
    }
    p.pos = p.pos + 1
    out = ""
    start = p.pos
    while (p.pos <= p.len) {
        ch = substr(p.src, p.pos, 1)
        if (ch == char(34)) {
            if (p.pos > start) out = out + substr(p.src, start, p.pos - start)
            p.pos = p.pos + 1
            return(out)
        }
        if (ch == "\") {
            if (p.pos > start) out = out + substr(p.src, start, p.pos - start)
            p.pos = p.pos + 1
            if (p.pos > p.len) _error(3498, "markovcea JSON parser: unterminated escape")
            nxt = substr(p.src, p.pos, 1)
            if (nxt == char(34))      out = out + char(34)
            else if (nxt == "\")      out = out + "\"
            else if (nxt == "/")      out = out + "/"
            else if (nxt == "n")      out = out + char(10)
            else if (nxt == "r")      out = out + char(13)
            else if (nxt == "t")      out = out + char(9)
            else if (nxt == "b")      out = out + char(8)
            else if (nxt == "f")      out = out + char(12)
            else if (nxt == "u") {
                p.pos = p.pos + 4
                out = out + "?"
            }
            else out = out + nxt
            p.pos = p.pos + 1
            start = p.pos
        }
        else {
            p.pos = p.pos + 1
        }
    }
    _error(3498, "markovcea JSON parser: unterminated string")
    return(out)
}

real scalar _mcea_parse_value(struct _mcea_jparser scalar p)
{
    string scalar ch, key, tok
    real scalar idx, child, start
    string colvector keys
    real colvector kids

    _mcea_skip_ws(p)
    if (p.pos > p.len) _error(3498, "markovcea JSON parser: unexpected EOF")
    ch = substr(p.src, p.pos, 1)

    if (ch == "{") {
        idx = _mcea_alloc_node(p, 5)
        p.pos = p.pos + 1
        _mcea_skip_ws(p)
        if (p.pos <= p.len && substr(p.src, p.pos, 1) == "}") {
            p.pos = p.pos + 1
            return(idx)
        }
        keys = J(0, 1, "")
        kids = J(0, 1, .)
        while (1) {
            _mcea_skip_ws(p)
            key = _mcea_parse_string_raw(p)
            _mcea_skip_ws(p)
            if (substr(p.src, p.pos, 1) != ":") {
                _error(3498, "markovcea JSON parser: expected ':' after key")
            }
            p.pos = p.pos + 1
            child = _mcea_parse_value(p)
            keys = keys \ key
            kids = kids \ child
            _mcea_skip_ws(p)
            ch = substr(p.src, p.pos, 1)
            if (ch == ",") {
                p.pos = p.pos + 1
            }
            else if (ch == "}") {
                p.pos = p.pos + 1
                break
            }
            else {
                _error(3498, "markovcea JSON parser: expected ',' or '}' in object")
            }
        }
        p.nodes[idx].keys = keys
        p.nodes[idx].children = kids
        return(idx)
    }

    if (ch == "[") {
        idx = _mcea_alloc_node(p, 4)
        p.pos = p.pos + 1
        _mcea_skip_ws(p)
        if (p.pos <= p.len && substr(p.src, p.pos, 1) == "]") {
            p.pos = p.pos + 1
            return(idx)
        }
        kids = J(0, 1, .)
        while (1) {
            child = _mcea_parse_value(p)
            kids = kids \ child
            _mcea_skip_ws(p)
            ch = substr(p.src, p.pos, 1)
            if (ch == ",") {
                p.pos = p.pos + 1
            }
            else if (ch == "]") {
                p.pos = p.pos + 1
                break
            }
            else {
                _error(3498, "markovcea JSON parser: expected ',' or ']' in array")
            }
        }
        p.nodes[idx].children = kids
        return(idx)
    }

    if (ch == char(34)) {
        idx = _mcea_alloc_node(p, 3)
        p.nodes[idx].str = _mcea_parse_string_raw(p)
        return(idx)
    }

    if (substr(p.src, p.pos, 4) == "true") {
        idx = _mcea_alloc_node(p, 1)
        p.nodes[idx].num = 1
        p.pos = p.pos + 4
        return(idx)
    }
    if (substr(p.src, p.pos, 5) == "false") {
        idx = _mcea_alloc_node(p, 1)
        p.nodes[idx].num = 0
        p.pos = p.pos + 5
        return(idx)
    }
    if (substr(p.src, p.pos, 4) == "null") {
        idx = _mcea_alloc_node(p, 0)
        p.nodes[idx].num = .
        p.pos = p.pos + 4
        return(idx)
    }

    // Number
    start = p.pos
    while (p.pos <= p.len) {
        ch = substr(p.src, p.pos, 1)
        if ((ch >= "0" && ch <= "9") || ch == "-" || ch == "+" ||
            ch == "." || ch == "e" || ch == "E") {
            p.pos = p.pos + 1
        }
        else {
            break
        }
    }
    tok = substr(p.src, start, p.pos - start)
    idx = _mcea_alloc_node(p, 2)
    p.nodes[idx].num = strtoreal(tok)
    return(idx)
}

real scalar _mcea_jget(struct _mcea_jparser scalar p, real scalar obj_idx, string scalar key)
{
    real scalar i, n
    if (obj_idx <= 0) return(0)
    if (p.nodes[obj_idx].kind != 5) return(0)
    n = rows(p.nodes[obj_idx].keys)
    for (i = 1; i <= n; i++) {
        if (p.nodes[obj_idx].keys[i] == key) {
            return(p.nodes[obj_idx].children[i])
        }
    }
    return(0)
}

real scalar _mcea_jnum(struct _mcea_jparser scalar p, real scalar obj_idx, string scalar key)
{
    real scalar id
    id = _mcea_jget(p, obj_idx, key)
    if (id <= 0) return(.)
    if (p.nodes[id].kind == 0) return(.)
    return(p.nodes[id].num)
}

string scalar _mcea_jstr(struct _mcea_jparser scalar p, real scalar obj_idx, string scalar key)
{
    real scalar id
    id = _mcea_jget(p, obj_idx, key)
    if (id <= 0) return("")
    if (p.nodes[id].kind != 3) return("")
    return(p.nodes[id].str)
}

string scalar _mcea_clean_matname(string scalar s)
{
    string scalar out
    out = subinstr(strtrim(s), " ", "_", .)
    out = subinstr(out, "-", "_", .)
    out = subinstr(out, "(", "", .)
    out = subinstr(out, ")", "", .)
    out = subinstr(out, ".", "_", .)
    if (out == "" || regexm(out, "^[0-9]")) out = "s_" + out
    if (strlen(out) > 28) out = substr(out, 1, 28)
    return(out)
}

void _markovcea_parse_and_extract(
    string scalar json_path,
    string scalar m_frontier_name,
    string scalar m_nmb_name,
    string scalar m_ceac_name,
    string scalar m_evpi_name,
    string scalar m_evppi_name,
    string scalar user_snames_str,
    string scalar user_pnames_str)
{
    string colvector lines
    struct _mcea_jparser scalar p
    real scalar root, fr_id, fr_rows_id, fr_idx_id, nmb_id, ceac_id, ceac_pts_id
    real scalar ceac_snames_id, evpi_id, evpi_pts_id, evppi_id, gam_id, poly_id
    real scalar d_cnt, k_cnt, p_cnt, i, d, row_id, pt_id, probs_id, g_pts_id, p_pts_id
    real scalar n_draws, n_threads, elapsed_ms, wtp_ref, ref_k, idx_100k, st_code
    real matrix M_fr, M_nmb, M_ceac, M_evpi, M_evppi
    string rowvector snames, pnames, ceac_cols
    string matrix rstripe, cstripe
    string scalar st_str, s_all, p_all, s_label

    lines = cat(json_path)
    p.src = invtokens(lines', char(10))
    p.len = strlen(p.src)
    p.pos = 1
    p.n_nodes = 0
    p.cap = 0
    p.nodes = _mcea_jnode(0, 1)

    root = _mcea_parse_value(p)

    n_draws    = _mcea_jnum(p, root, "n_draws")
    n_threads  = _mcea_jnum(p, root, "threads")
    elapsed_ms = _mcea_jnum(p, root, "elapsed_ms")

    ceac_id = _mcea_jget(p, root, "ceac_ceaf")
    ceac_snames_id = _mcea_jget(p, ceac_id, "strategy_names")
    d_cnt = rows(p.nodes[ceac_snames_id].children)

    if (strtrim(user_snames_str) != "") {
        snames = tokens(user_snames_str)
    }
    else {
        snames = J(1, d_cnt, "")
        for (d = 1; d <= d_cnt; d++) {
            snames[d] = p.nodes[p.nodes[ceac_snames_id].children[d]].str
        }
    }

    // 1. Frontier matrix (D x 7)
    fr_id = _mcea_jget(p, root, "frontier")
    if (fr_id <= 0) fr_id = _mcea_jget(p, root, "psa_frontier")
    fr_idx_id  = _mcea_jget(p, fr_id, "frontier_indices")
    fr_rows_id = _mcea_jget(p, fr_id, "rows")
    M_fr = J(rows(p.nodes[fr_rows_id].children), 7, .)
    rstripe = J(rows(M_fr), 2, "")
    for (i = 1; i <= rows(M_fr); i++) {
        row_id = p.nodes[fr_rows_id].children[i]
        M_fr[i, 1] = _mcea_jnum(p, row_id, "strategy_index")
        M_fr[i, 2] = _mcea_jnum(p, row_id, "expected_cost")
        M_fr[i, 3] = _mcea_jnum(p, row_id, "expected_qaly")
        st_str = _mcea_jstr(p, row_id, "status")
        if (st_str == "undominated") st_code = 0
        else if (st_str == "strictly_dominated") st_code = 1
        else st_code = 2
        M_fr[i, 4] = st_code
        M_fr[i, 5] = _mcea_jnum(p, row_id, "incremental_cost")
        M_fr[i, 6] = _mcea_jnum(p, row_id, "incremental_qaly")
        M_fr[i, 7] = _mcea_jnum(p, row_id, "icer")
        d = M_fr[i, 1] + 1
        s_label = (d >= 1 && d <= cols(snames) ? snames[d] : _mcea_jstr(p, row_id, "strategy_name"))
        rstripe[i, 2] = _mcea_clean_matname(s_label)
    }
    st_matrix(m_frontier_name, M_fr)
    st_matrixrowstripe(m_frontier_name, rstripe)
    cstripe = (J(7, 1, ""), ("strat_idx" \ "exp_cost" \ "exp_qaly" \ "status" \ "inc_cost" \ "inc_qaly" \ "icer"))
    st_matrixcolstripe(m_frontier_name, cstripe)

    // 2. Reference NMB matrix (D x 6)
    nmb_id = _mcea_jget(p, root, "nmb_reference")
    M_nmb = J(rows(p.nodes[nmb_id].children), 6, .)
    rstripe = J(rows(M_nmb), 2, "")
    wtp_ref = .
    for (i = 1; i <= rows(M_nmb); i++) {
        row_id = p.nodes[nmb_id].children[i]
        if (i == 1) wtp_ref = _mcea_jnum(p, row_id, "wtp")
        M_nmb[i, 1] = _mcea_jnum(p, row_id, "strategy_index")
        M_nmb[i, 2] = _mcea_jnum(p, row_id, "mean_nmb")
        M_nmb[i, 3] = _mcea_jnum(p, row_id, "sd_nmb")
        M_nmb[i, 4] = _mcea_jnum(p, row_id, "mean_inmb")
        M_nmb[i, 5] = _mcea_jnum(p, row_id, "mean_nhb")
        M_nmb[i, 6] = _mcea_jnum(p, row_id, "prob_inmb_positive")
        d = M_nmb[i, 1] + 1
        s_label = (d >= 1 && d <= cols(snames) ? snames[d] : _mcea_jstr(p, row_id, "strategy_name"))
        rstripe[i, 2] = _mcea_clean_matname(s_label)
    }
    st_matrix(m_nmb_name, M_nmb)
    st_matrixrowstripe(m_nmb_name, rstripe)
    cstripe = (J(6, 1, ""), ("strat_idx" \ "mean_nmb" \ "sd_nmb" \ "mean_inmb" \ "mean_nhb" \ "prob_pos"))
    st_matrixcolstripe(m_nmb_name, cstripe)

    // 3. CEAC / CEAF matrix (K x (D + 3))
    ceac_pts_id = _mcea_jget(p, ceac_id, "points")
    k_cnt = rows(p.nodes[ceac_pts_id].children)
    M_ceac = J(k_cnt, 3 + d_cnt, .)
    rstripe = J(k_cnt, 2, "")
    ref_k = 1
    idx_100k = 0
    for (i = 1; i <= k_cnt; i++) {
        pt_id = p.nodes[ceac_pts_id].children[i]
        M_ceac[i, 1] = _mcea_jnum(p, pt_id, "wtp")
        M_ceac[i, 2] = _mcea_jnum(p, pt_id, "optimal_strategy")
        M_ceac[i, 3] = _mcea_jnum(p, pt_id, "ceaf_prob")
        probs_id = _mcea_jget(p, pt_id, "ceac_probs")
        for (d = 1; d <= d_cnt; d++) {
            M_ceac[i, 3 + d] = p.nodes[p.nodes[probs_id].children[d]].num
        }
        rstripe[i, 2] = "wtp_" + strofreal(i)
        if (!missing(wtp_ref) && abs(M_ceac[i, 1] - wtp_ref) < 1e-6) ref_k = i
        if (abs(M_ceac[i, 1] - 100000) < 1) idx_100k = i
    }
    ceac_cols = ("wtp", "opt_strat", "ceaf_prob")
    for (d = 1; d <= d_cnt; d++) {
        ceac_cols = (ceac_cols, "ceac_" + strofreal(d - 1))
    }
    st_matrix(m_ceac_name, M_ceac)
    st_matrixrowstripe(m_ceac_name, rstripe)
    st_matrixcolstripe(m_ceac_name, (J(cols(ceac_cols), 1, ""), ceac_cols'))

    // 4. Exact EVPI matrix (K x 4)
    evpi_id = _mcea_jget(p, root, "evpi")
    evpi_pts_id = _mcea_jget(p, evpi_id, "points")
    M_evpi = J(k_cnt, 4, .)
    for (i = 1; i <= k_cnt; i++) {
        pt_id = p.nodes[evpi_pts_id].children[i]
        M_evpi[i, 1] = _mcea_jnum(p, pt_id, "wtp")
        M_evpi[i, 2] = _mcea_jnum(p, pt_id, "optimal_strategy")
        M_evpi[i, 3] = _mcea_jnum(p, pt_id, "evpi")
        M_evpi[i, 4] = _mcea_jnum(p, pt_id, "mcse")
    }
    st_matrix(m_evpi_name, M_evpi)
    st_matrixrowstripe(m_evpi_name, rstripe)
    st_matrixcolstripe(m_evpi_name, (J(4, 1, ""), ("wtp" \ "opt_strat" \ "evpi" \ "mcse")))

    // 5. SOB (2014) EVPPI matrix (K x 5) when parameters exist
    evppi_id = _mcea_jget(p, root, "evppi")
    gam_id   = _mcea_jget(p, evppi_id, "gam_spline")
    poly_id  = _mcea_jget(p, evppi_id, "polynomial_deg3")
    p_cnt    = _mcea_jnum(p, root, "n_parameters")
    pnames   = J(1, 0, "")

    if (gam_id > 0 && poly_id > 0) {
        g_pts_id = _mcea_jget(p, gam_id, "points")
        p_pts_id = _mcea_jget(p, poly_id, "points")
        M_evppi = J(k_cnt, 5, .)
        for (i = 1; i <= k_cnt; i++) {
            pt_id = p.nodes[g_pts_id].children[i]
            M_evppi[i, 1] = _mcea_jnum(p, pt_id, "wtp")
            M_evppi[i, 2] = _mcea_jnum(p, pt_id, "evppi")
            M_evppi[i, 3] = _mcea_jnum(p, pt_id, "evppi_to_evpi_ratio")
            pt_id = p.nodes[p_pts_id].children[i]
            M_evppi[i, 4] = _mcea_jnum(p, pt_id, "evppi")
            M_evppi[i, 5] = _mcea_jnum(p, pt_id, "evppi_to_evpi_ratio")
        }
        st_matrix(m_evppi_name, M_evppi)
        st_matrixrowstripe(m_evppi_name, rstripe)
        st_matrixcolstripe(m_evppi_name, (J(5, 1, ""), ("wtp" \ "evppi_gam" \ "ratio_gam" \ "evppi_poly" \ "ratio_poly")))

        if (strtrim(user_pnames_str) != "") {
            pnames = tokens(user_pnames_str)
        }
        else {
            row_id = _mcea_jget(p, gam_id, "parameter_names")
            if (row_id > 0) {
                pnames = J(1, rows(p.nodes[row_id].children), "")
                for (i = 1; i <= cols(pnames); i++) {
                    pnames[i] = p.nodes[p.nodes[row_id].children[i]].str
                }
            }
        }
        if (missing(p_cnt)) p_cnt = cols(pnames)

        st_local("__mcea_has_evppi", "1")
        st_local("__mcea_evppi_gam_ref",       strtrim(strofreal(M_evppi[ref_k, 2], "%25.17g")))
        st_local("__mcea_evppi_gam_ratio_ref", strtrim(strofreal(M_evppi[ref_k, 3], "%25.17g")))
        st_local("__mcea_evppi_poly_ref",       strtrim(strofreal(M_evppi[ref_k, 4], "%25.17g")))
        st_local("__mcea_evppi_poly_ratio_ref", strtrim(strofreal(M_evppi[ref_k, 5], "%25.17g")))
        if (idx_100k > 0) {
            st_local("__mcea_evppi_gam_100k",  strtrim(strofreal(M_evppi[idx_100k, 2], "%25.17g")))
            st_local("__mcea_evppi_poly_100k", strtrim(strofreal(M_evppi[idx_100k, 4], "%25.17g")))
        }
    }
    else {
        st_matrix(m_evppi_name, J(1, 1, .))
        if (missing(p_cnt)) p_cnt = 0
        st_local("__mcea_has_evppi", "0")
    }

    s_all = invtokens(snames)
    p_all = (cols(pnames) > 0 ? invtokens(pnames) : "")

    st_local("__mcea_input_mode",     _mcea_jstr(p, root, "input_mode"))
    st_local("__mcea_n_draws",        strtrim(strofreal(n_draws, "%20.0f")))
    st_local("__mcea_n_strategies",   strtrim(strofreal(d_cnt, "%20.0f")))
    st_local("__mcea_n_parameters",   strtrim(strofreal(p_cnt, "%20.0f")))
    st_local("__mcea_n_wtp",          strtrim(strofreal(k_cnt, "%20.0f")))
    st_local("__mcea_n_frontier",     strtrim(strofreal(rows(p.nodes[fr_idx_id].children), "%20.0f")))
    st_local("__mcea_threads",        strtrim(strofreal(n_threads, "%20.0f")))
    st_local("__mcea_elapsed_ms",     strtrim(strofreal(elapsed_ms, "%25.17g")))
    st_local("__mcea_wtp_ref",        strtrim(strofreal(M_ceac[ref_k, 1], "%25.17g")))
    st_local("__mcea_opt_strategy",   strtrim(strofreal(M_ceac[ref_k, 2], "%20.0f")))
    st_local("__mcea_ceaf_ref",       strtrim(strofreal(M_ceac[ref_k, 3], "%25.17g")))
    st_local("__mcea_evpi_ref",       strtrim(strofreal(M_evpi[ref_k, 3], "%25.17g")))
    st_local("__mcea_evpi_mcse_ref",  strtrim(strofreal(M_evpi[ref_k, 4], "%25.17g")))
    st_local("__mcea_strategy_names", s_all)
    st_local("__mcea_param_names",    p_all)

    if (idx_100k > 0) {
        st_local("__mcea_has_100k",      "1")
        st_local("__mcea_opt_100k",      strtrim(strofreal(M_ceac[idx_100k, 2], "%20.0f")))
        st_local("__mcea_ceaf_100k",     strtrim(strofreal(M_ceac[idx_100k, 3], "%25.17g")))
        st_local("__mcea_evpi_100k",     strtrim(strofreal(M_evpi[idx_100k, 3], "%25.17g")))
        st_local("__mcea_evpi_mcse_100k", strtrim(strofreal(M_evpi[idx_100k, 4], "%25.17g")))
    }
    else {
        st_local("__mcea_has_100k", "0")
    }
}
end
