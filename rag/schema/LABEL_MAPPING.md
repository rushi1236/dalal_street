# Label Mapping — Cross-Company Analysis
# Based on: Zomato fy25.json (actual), structuring.yaml (intended), excel_to_json_FINAL.py (extraction logic)

---

## KEY INSIGHT FROM READING THE CODE

Labels are extracted VERBATIM from Excel sheets.
`normalize_label()` only strips footnote markers (*†), trailing colons/dots, and collapses whitespace.
No semantic normalization. So "Revenue from operations" and "Revenue from Operations" are different strings.
Our extractor already lowercases for matching — `item_label.lower() == label_lower` — so case is handled.
But wording differences across companies are NOT handled.

---

## COMPANY PROFILES (affects what labels exist)

| Company | Type | COGS exists? | Gross Margin? | Traditional Capex? | Special notes |
|---------|------|-------------|---------------|-------------------|---------------|
| Asian Paints | Mfg / Consumer | YES — materials | YES | YES — plant expansion | Standard Ind AS |
| Titan | Retail / Jewellery | YES — stock-in-trade | YES | YES — stores | Huge WC swings (gold inventory) |
| Dixon | EMS / Mfg | YES — materials | YES | YES — high capex phase | Key spec test case |
| Zomato | Tech Platform | PARTIAL — delivery infra | YES (72.5%) | LOW — PPE small | Lease liabilities as debt |
| Bajaj Finance | NBFC | NO | NO (N/A) | LOW — tech/branch | Completely diff P&L |

---

## METRIC-BY-METRIC LABEL MAPPING

### 1. REVENUE
**Standard Ind AS label:** "Revenue from operations"
All 5 companies will have this EXACT label.
Zomato confirmed: "Revenue from operations" = 20243 ✅

Priority list for factual_lookup:
```
1. "Revenue from operations"        ← ALL companies, standard Ind AS label
2. "Total income (I)"               ← Fallback if company uses total income
3. "Net sales"                      ← Older format companies
```
**Action:** Keep current approach, single label covers all.

---

### 2. PAT
**Zomato actual:** "Profit/(loss) for the year (IX=VII-VIII)" = 527

Pattern varies significantly:
```
Asian Paints: "Profit for the year"  OR  "Profit after tax for the year"
Titan:        "Profit for the year"
Dixon:        "Profit for the year"  OR  "Net profit for the year"
Zomato:       "Profit/(loss) for the year (IX=VII-VIII)"    ← has roman numeral suffix
Bajaj Finance:"Profit for the year"
```

Priority list:
```
1. "Profit/(loss) for the year"      ← regex: contains "profit" + "year" (catches all variants)
2. "Profit for the year"
3. "Net profit for the year"
4. "Profit after tax"
5. "PROFIT AFTER TAX"
```
**Action:** Switch from exact match to CONTAINS-based matching for PAT.

---

### 3. PBT (Profit Before Tax)
**Zomato actual:** "Profit/(loss) before tax (VII=V-VI)" = 697

```
All companies: "Profit before tax" or "Profit/(loss) before tax (VII=...)"
```

Priority list:
```
1. "Profit/(loss) before tax"        ← regex/contains: "profit" + "before tax"
2. "Profit before tax"
3. "Profit before exceptional items and tax"  ← if exceptional items present
```

---

### 4. DEPRECIATION & AMORTISATION
**Zomato P&L actual:** "Depreciation and amortisation expenses" = 863

```
Asian Paints: "Depreciation and amortisation expense"    ← singular "expense"
Titan:        "Depreciation and amortisation expense"
Dixon:        "Depreciation and amortisation expense"
Zomato:       "Depreciation and amortisation expenses"   ← plural "expenses"
Bajaj Finance:"Depreciation and amortisation"            ← no "expense(s)"
```
⚠️ The s/no-s difference will break exact matching.

Priority list:
```
1. "Depreciation and amortisation expenses"   ← Zomato
2. "Depreciation and amortisation expense"    ← Asian Paints, Titan, Dixon
3. "Depreciation and amortisation"            ← Bajaj Finance
4. "Depreciation"                             ← screener fallback
```

---

### 5. FINANCE COSTS / INTEREST
**Zomato actual:** "Finance costs" = 154

```
All Ind AS companies use: "Finance costs"   ← STANDARD label
Bajaj Finance EXCEPTION: their "Finance costs" will be huge (interest on deposits/NCDs)
```

Priority list:
```
1. "Finance costs"                           ← ALL companies, standard
2. "Finance cost"                            ← typo variant
3. "Interest expense"                        ← older format
```

---

### 6. EBITDA — ALWAYS COMPUTE, NEVER SEARCH
**Confirmed from structuring.yaml:** "Calculate from EBIT + Depreciation if available"
No company explicitly reports EBITDA as a line item in Ind AS statements.

Formula (confirmed):
```
EBIT   = PBT + Finance costs
EBITDA = EBIT + Depreciation & Amortisation
```
Zomato verification: 697 + 154 + 863 = 1714 ✅

**Action:** DELETE all EBITDA label searches. Always compute.

---

### 7. GROSS MARGIN — COGS VARIES BY COMPANY TYPE

This is the most complex metric. COGS label differs by business type:

**Manufacturing (Asian Paints, Dixon):**
```
Primary COGS: "Cost of materials consumed"
Secondary:    "Changes in inventories of finished goods and WIP"
Also:         "Purchases of stock-in-trade" (if any traded goods)
```

**Retail / Trading (Titan, Zomato):**
```
Primary COGS: "Purchases of stock-in-trade"
Inventory:    "Changes in inventories of stock-in-trade"
```
Zomato confirmed: "Purchases of stock-in-trade" = 5653, "Changes in inventories of stock-in-trade" = -88

**NBFC (Bajaj Finance):**
```
NO COGS. Gross Margin = NOT APPLICABLE.
Set gross_margin = None, gross_margin_available = False
```

**Sign convention WARNING:**
fy25.json: inventory change = -88 (negative = inventory INCREASED, less expense recognized)
screener:  inventory change = +88 (positive same number, opposite sign)
COGS = purchases + inventory_change (using fy25.json sign) = 5653 + (-88) = 5565 ✅

Priority list for COGS:
```
Manufacturing:
  1. "Cost of materials consumed"
  2. "Changes in inventories of finished goods, work-in-progress and stock-in-trade"

Trading/Retail:
  1. "Purchases of stock-in-trade"
  2. "Changes in inventories of stock-in-trade"

Detection logic:
  If "Cost of materials consumed" exists → MANUFACTURING mode
  Elif "Purchases of stock-in-trade" exists → TRADING mode
  Else → gross_margin = None (NBFC or unknown)
```

---

### 8. CFO
**Zomato actual:** "Net cash generated from/(used in) operating activities (A)" = 308
The "(A)" suffix is Zomato-specific. Other companies might use "(A)", "A", or nothing.

```
Asian Paints: "Net cash flows from/(used in) operating activities"    OR
              "Net cash generated from operating activities"
Titan:        "Net cash from operating activities"
Dixon:        "Net cash generated from operating activities (A)"       ← same as Zomato
Zomato:       "Net cash generated from/(used in) operating activities (A)"
Bajaj Finance:"Net cash flow from operating activities"
```

Priority list (use CONTAINS-based matching):
```
CONTAINS: "operating activities" AND is NOT a section header AND value is not None
Best match: the label that contains "net cash" + "operating"
```

**Action:** Switch from exact label match to CONTAINS logic for CFO.

---

### 9. CAPEX — BIGGEST LABEL VARIATION
**Zomato actual:** "Purchase of PPE (including CWIP)" = -936 (negative, cash outflow)

```
Asian Paints: "Payments for purchase of property, plant and equipment"  
              OR "Purchase of property, plant and equipment"
Titan:        "Purchase of property, plant and equipment"
              + "Purchase of right-of-use assets" (stores)
Dixon:        "Purchase of property, plant and equipment"
              OR "Payment for purchase of property, plant and equipment"
Zomato:       "Purchase of PPE (including CWIP)"           ← abbreviated
Bajaj Finance:"Purchase of property, plant and equipment"  ← low value, tech infra
```

⚠️ All are in the CASH_FLOW section under INVESTING ACTIVITIES.
⚠️ Values are NEGATIVE in fy25.json (cash outflow). Take abs() to get positive capex.
⚠️ Do NOT include "Acquisition of businesses" or "Investment in mutual funds" as capex.

Priority list (CONTAINS-based, INVESTING section only):
```
1. CONTAINS "purchase of ppe"                         ← Zomato abbreviation
2. CONTAINS "purchase of property, plant and equipment"  ← Standard
3. CONTAINS "payments for" + "property, plant"        ← Asian Paints variant
4. CONTAINS "capital expenditure"                     ← if explicitly labeled
5. CONTAINS "acquisition of" + "fixed assets"        ← older format
```

**Action:** Use CONTAINS matching within CASH_FLOW section. Take abs() of result.

---

### 10. TOTAL EQUITY
**Zomato actual:** "Total equity" = 30310

```
All Ind AS companies: "Total equity"                     ← STANDARD
Bajaj Finance:        "Total equity"                     ← same
Alternate if missing: "Equity share capital" + "Other equity"  ← component sum
```

Priority list:
```
1. "Total equity"                                ← All companies
2. "Equity attributable to owners"               ← if Total equity not present
3. sum("Equity share capital" + "Other equity")  ← component fallback
```

---

### 11. TOTAL ASSETS
**Zomato actual:** "TOTAL ASSETS" = 35623 (ALL CAPS)

```
Zomato:       "TOTAL ASSETS"   ← all caps
Asian Paints: "Total assets"   ← title case
Titan:        "Total assets"
Dixon:        "Total assets"
Bajaj Finance:"Total assets"
```
Case-insensitive matching already in code — `label_lower == label_lower`. ✅

Priority list:
```
1. "Total assets" (case-insensitive)             ← ALL companies
```

---

### 12. TOTAL DEBT / BORROWINGS — COMPANY-SPECIFIC
**Zomato actual:** No "Borrowings" label! Uses Lease Liabilities:
- "Lease liabilities" (non-current, row 43) = 1654
- "Lease liabilities" (current, row 51) = 391
- Total: 2045 (matches screener "Borrowings" = 2045)

```
Asian Paints: "Borrowings" (non-current)  +  "Borrowings" (current)     ← traditional debt
Titan:        "Borrowings" (non-current)  +  "Borrowings" (current)
              + "Lease liabilities" (if material)
Dixon:        "Borrowings" (non-current)  +  "Borrowings" (current)     ← bank loans for capex
Zomato:       NO "Borrowings" label — only "Lease liabilities"
Bajaj Finance:"Debt securities" + "Borrowings (other than debt securities)"
              + "Deposits"  ← MASSIVE — this is their funding base
```

⚠️ "Lease liabilities" appears TWICE in fy25.json (rows 43 and 51) — must sum both.
⚠️ Bajaj Finance debt label structure is unique to NBFCs.

Priority strategy (per company type):
```
Try in order:
1. Sum all "Borrowings" labels (current + non-current)
2. If sum is 0 or None, sum all "Lease liabilities" labels
3. For Bajaj Finance: sum "Debt securities" + "Borrowings (other than debt securities)"
```

**Better approach:** Sum ALL instances of:
- "Borrowings" (any variation)
- "Lease liabilities" (any)
- "Debt securities" (Bajaj Finance specific)

Then use max of (borrowings_sum, lease_sum) or total of all.

---

### 13. CURRENT LIABILITIES
**Zomato actual:** "Total current liabilities" = 3326

```
All companies: "Total current liabilities"               ← STANDARD Ind AS
```
Priority:
```
1. "Total current liabilities" (case-insensitive)        ← ALL companies
```

---

### 14. CURRENT ASSETS
**Zomato actual:** "Total current assets" = 11701

```
All companies: "Total current assets"                    ← STANDARD Ind AS
```
Priority:
```
1. "Total current assets" (case-insensitive)             ← ALL companies
```

---

### 15. INVENTORY
**Zomato actual:** "Inventories" = 176 (in BALANCE SHEET)

```
All companies: "Inventories"                             ← STANDARD Ind AS
Bajaj Finance: None (financial company)
```
Priority:
```
1. "Inventories" (case-insensitive)                      ← All non-financial companies
```

---

### 16. TRADE RECEIVABLES
**Zomato actual:** "Trade receivables" = 1946 (in current assets section)

```
All companies: "Trade receivables"                       ← STANDARD Ind AS
Bajaj Finance: "Receivables" or none (they have "Loans" instead)
```

---

### 17. TRADE PAYABLES — NEEDS CHILD-ROW SUMMING
**Zomato actual:** Parent label "Trade payables" has value = null (is_section = true!)
Child rows: "- Micro enterprises and small enterprises" = 75, "- Other than micro enterprises" = 1461
Sum = 1536

This split (MSME + Others) is MANDATORY under Ind AS — ALL companies will have this structure.
The parent "Trade payables" label will ALWAYS have null value.

```
Strategy: Sum all child rows that appear after "Trade payables" section header
  Row with is_section=True, label="Trade payables" marks the section
  Next rows with is_section=False are the children
  Sum all children until next section starts
```

---

## BAJAJ FINANCE — SPECIAL CASE HANDLING

Bajaj Finance is an NBFC. Its financial statements are structurally different:

**Revenue:** "Revenue from operations" = net interest income + fees + other income
**COGS:** NONE — no physical goods
**Gross Margin:** NOT APPLICABLE — set to None
**EBIT:** PBT + Finance costs, but Finance costs are huge (interest paid on NCDs/deposits)
**ROCE:** Less meaningful — capital employed includes huge loan book
**ROE:** The primary ratio for NBFCs (Bajaj Finance ROE was ~20%+ historically)
**Debt:** "Debt securities" + "Borrowings (other than debt securities)" — their funding base, not operational debt
**Capex:** Very small (branches, IT) — not a key metric

**Decision:** 
- Calculate all standard ratios but add flag `"is_nbfc": True`
- Set `gross_margin = None`, `gross_margin_available = False`
- ROCE will compute but interpret differently in tier_analysis
- ROE is the primary metric for Bajaj Finance tier check

---

## SUMMARY: WHAT CHANGES IN FACTUAL_LOOKUP.PY

### FROM exact label match → CONTAINS-based match for:
- PAT: CONTAINS "profit" + "year" (not "before" — that's PBT)
- PBT: CONTAINS "profit" + "before tax"
- CFO: CONTAINS "net cash" + "operating activities"
- Capex: CONTAINS "purchase" + "property, plant" OR "purchase of ppe"

### FROM single label → priority list for:
- Depreciation: try "expenses" then "expense" then bare "amortisation"
- Total equity: try "Total equity" then compute from components
- Debt: sum ALL borrowing-type labels, not just one

### FROM None → computed for:
- EBITDA: always PBT + Finance costs + Depreciation
- FCF: CFO − Capex (when capex available)
- Capex: found in investing activities section
- Gross Margin: Revenue − COGS / Revenue (with company-type detection)

### NEW — multi-year pass counting in get_metrics_all_years():
- roce_years_above_18: count of years where ROCE ≥ 18%
- roce_years_above_12: count of years where ROCE ≥ 12%
- roe_years_above_15: count of years where ROE ≥ 15%
- fcf_positive_years: count of years where FCF > 0
- pat_positive_years: count of years where PAT > 0
- cfo_positive_years: count of years where CFO > 0
- op_profit_positive_years: count of years where EBIT > 0
- roce_trend: "improving" / "deteriorating" / "stable"
- pat_yoy_fy25: (pat_fy25 - pat_fy24) / pat_fy24 * 100
- revenue_yoy_fy25: (rev_fy25 - rev_fy24) / rev_fy24 * 100
- margin_compression_pp: pat_margin_fy25 - pat_margin_fy24 (negative = compression)
- capex_pct_revenue: capex / revenue * 100

### SPECIAL FLAGS:
- is_nbfc: True for Bajaj Finance
- gross_margin_available: False for Bajaj Finance
- fcf_available: False when capex is None (screener-only data)

### TRADE PAYABLES — section-aware summing:
- Find "Trade payables" section header
- Sum all immediate non-section children

---

## VERIFICATION NUMBERS (Zomato FY25)

| Metric | Expected | Formula |
|--------|----------|---------|
| Revenue | 20,243 | "Revenue from operations" |
| PAT | 527 | "Profit/(loss) for the year (IX=VII-VIII)" |
| PBT | 697 | "Profit/(loss) before tax (VII=V-VI)" |
| D&A | 863 | "Depreciation and amortisation expenses" |
| Finance Costs | 154 | "Finance costs" |
| EBIT | 851 | PBT + Finance costs = 697 + 154 |
| EBITDA | 1,714 | EBIT + D&A = 851 + 863 |
| PAT Margin | 2.6% | 527 / 20243 × 100 |
| EBITDA Margin | 8.5% | 1714 / 20243 × 100 |
| COGS | 5,565 | 5653 + (-88) |
| Gross Margin | 72.5% | (20243 - 5565) / 20243 × 100 |
| Total Assets | 35,623 | "TOTAL ASSETS" |
| Total Equity | 30,310 | "Total equity" |
| Current Liabilities | 3,326 | "Total current liabilities" |
| Current Assets | 11,701 | "Total current assets" |
| Working Capital | 8,375 | 11701 - 3326 |
| Inventory | 176 | "Inventories" |
| Trade Receivables | 1,946 | "Trade receivables" |
| Trade Payables | 1,536 | 75 + 1461 (MSME + Others) |
| CFO | 308 | "Net cash generated from/(used in) operating activities (A)" |
| Capex | 936 | abs("Purchase of PPE (including CWIP)") = abs(-936) |
| FCF | -628 | CFO - Capex = 308 - 936 |
| Capex % Revenue | 4.6% | 936 / 20243 × 100 |
| Debt | 2,045 | Lease liab NC (1654) + Lease liab C (391) |
| Debt/Equity | 6.7% | 2045 / 30310 × 100 |
| Capital Employed | 32,297 | 35623 - 3326 |
| ROCE | 2.6% | 851 / 32297 × 100 |
| ROE | 1.7% | 527 / 30310 × 100 |

---

## NOW READY TO CODE

Confirmed approach:
- EBITDA: always formula (agreed ✅)
- Screener capex=None/fcf_available=False (agreed ✅)
- Trade payables: sum child rows (agreed ✅)
- CONTAINS-based matching for variable labels
- Special-case Bajaj Finance (NBFC flag, no gross margin)
- Multi-year pass counting in get_metrics_all_years()
