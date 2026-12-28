# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Policy library, validity intervals and evaluation set
# MAGIC
# MAGIC **BricksterBank contact centre assistant, step 1 of 4.** This notebook builds the data the assistant answers from, and the questions it is measured against.
# MAGIC
# MAGIC | Step | What happens | Output |
# MAGIC |---|---|---|
# MAGIC | Generate | A synthetic policy library with the same problems as a real SharePoint library | Markdown files in a Unity Catalog volume |
# MAGIC | Bronze | Files are read as they are | `bronze_policy_files` |
# MAGIC | Silver | Metadata is parsed, and the validity interval of every version is derived | `silver_policy_docs` |
# MAGIC | Chunks | Section-aware chunks that carry country and validity | `policy_chunks` (source of the search index), `policy_chunks_purpose` (a chunking experiment) |
# MAGIC | Evaluate | Questions with ground truth that is correct by construction | `eval_questions` |
# MAGIC
# MAGIC **Why synthetic, and why these traps.** The assistant will be judged on the cases where naive retrieval gives a confident wrong answer, so the library is built to contain them:
# MAGIC
# MAGIC - **Superseded versions** that are still in the library and give a different number.
# MAGIC - **Upcoming versions** that are already published but not yet in force. "Take the newest" is wrong.
# MAGIC - **Country variants** of the same policy with different numbers. The agent does not say which country they are in.
# MAGIC - **Look-alike values** inside one document (Standard, Plus, Premier).
# MAGIC - **Group policies** that apply in every country.
# MAGIC - **Questions with no answer**, including policies that exist in another country only.
# MAGIC
# MAGIC All content is invented for this exercise. It is not real bank policy.

# COMMAND ----------

# DBTITLE 1,Configuration: catalog, schema and landing volume
CATALOG = "workspace"
SCHEMA = "bricksterbank_support"
VOLUME = "policy_landing"

FQ = f"{CATALOG}.{SCHEMA}"
LANDING = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/policies"   # stands in for the SharePoint library

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {FQ}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {FQ}.{VOLUME}")
print("schema:", FQ)
print("landing zone:", LANDING)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. The synthetic policy library
# MAGIC
# MAGIC The library is defined as data: one entry per policy family, with the facts that differ by country and by version. Documents and ground truth are both rendered from these definitions.

# COMMAND ----------

# DBTITLE 1,Corpus configuration
import re

AS_OF = "2026-12-15"     # "today" for the prototype. Fixed so that every run gives the same answers.
OPEN_END = "9999-12-31"  # sentinel for "no end date yet". Keeps index filters free of NULL logic.

COUNTRIES = {
    "UK": {"name": "United Kingdom", "cur": "£"},
    "DE": {"name": "Germany", "cur": "€"},
    "ES": {"name": "Spain", "cur": "€"},
    "GLOBAL": {"name": "Group-wide", "cur": ""},
}

# (key, heading). The section number is what answers cite.
SECTIONS = [
    ("purpose", "1. Purpose"),
    ("rules", "2. Policy rules"),
    ("procedure", "3. Agent procedure"),
    ("exceptions", "4. Exceptions"),
    ("escalation", "5. Escalation"),
    ("control", "6. Document control"),
]
SECTION_NO = {key: i + 1 for i, (key, _) in enumerate(SECTIONS)}

# COMMAND ----------

# DBTITLE 1,Policy definitions (country-specific)
# One entry per policy family. "facts" holds the values of the version that is in force
# on AS_OF. "history" lists every version as (version, effective_from, overrides, change
# note): an override is how an older or a future version differs from the current one.
TOPICS = {
    "card_disputes": {
        "code": "DSP", "title": "Card Disputes and Chargebacks", "product": "cards",
        "owner": "Cards Operations", "countries": ["UK", "DE", "ES"], "default_from": "2024-01-15",
        "purpose": "Sets out when a cardholder can dispute a debit or credit card transaction and how contact centre agents raise a chargeback with the card scheme.",
        "rules": [
            "A cardholder may dispute a card transaction within {dispute_window_days} days of the date the transaction was posted to the account.",
            "Disputes below {cur}{min_dispute_amount} are refunded as a goodwill gesture instead of being raised with the card scheme.",
            "Where the dispute is accepted for investigation, a provisional credit is applied to the account within {provisional_credit_days} business days.",
            "The cardholder must first try to resolve the issue with the merchant, unless the transaction is reported as fraud.",
        ],
        "procedure": [
            "Confirm the transaction details and the date it was posted.",
            "Check that the dispute is within the time limit in section 2.",
            "Complete form CB-204 (Chargeback Request) in the case management system and attach any evidence supplied by the cardholder.",
            "Tell the cardholder when to expect the provisional credit and that it can be reversed if the merchant successfully defends the chargeback.",
        ],
        "exceptions": [
            "Transactions reported as unauthorised are handled under the Unauthorised Transactions and Fraud Claims policy, not this policy.",
            "Disputes about cash withdrawals at ATMs are routed to the ATM Operations team.",
        ],
        "escalation": "Escalate to the Card Disputes Tier 2 queue if the cardholder has already been declined once or the amount exceeds {cur}{tier2_amount}. Tier 2 responds within 2 business days.",
        "facts": {
            "UK": {"dispute_window_days": "120", "min_dispute_amount": "10", "provisional_credit_days": "5", "tier2_amount": "2,500"},
            "DE": {"dispute_window_days": "100", "min_dispute_amount": "15", "provisional_credit_days": "10", "tier2_amount": "3,000"},
            "ES": {"dispute_window_days": "90", "min_dispute_amount": "10", "provisional_credit_days": "7", "tier2_amount": "2,000"},
        },
        "history": {
            "UK": [(1, "2023-06-01", {"dispute_window_days": "90"}, None),
                   (2, "2025-09-01", {}, "Dispute window extended from 90 to 120 days.")],
            "ES": [(1, "2023-06-01", {"dispute_window_days": "60"}, None),
                   (2, "2025-11-01", {}, "Dispute window extended from 60 to 90 days.")],
        },
        "questions": {
            "window": {"q": "A customer wants to dispute a card payment to a retailer. How long after the transaction can they still raise it?",
                       "a": "A cardholder can dispute a card transaction within {dispute_window_days} days of the date it was posted to the account.",
                       "keys": ["dispute_window_days"]},
            "provisional": {"q": "Once a chargeback is accepted for investigation, how quickly does the customer get the money back provisionally?",
                            "a": "A provisional credit is applied to the account within {provisional_credit_days} business days.",
                            "keys": ["provisional_credit_days"]},
            "small": {"q": "The disputed amount is tiny. Below what amount do we just refund instead of raising a chargeback?",
                      "a": "Disputes below {cur}{min_dispute_amount} are refunded as a goodwill gesture instead of being raised with the card scheme.",
                      "keys": ["min_dispute_amount"]},
            "form": {"q": "What is form CB-204 and when do I fill it in?", "section": "procedure",
                     "a": "CB-204 is the Chargeback Request form. The agent completes it in the case management system when raising a card dispute and attaches the cardholder's evidence."},
        },
    },
    "lost_stolen_card": {
        "code": "LSC", "title": "Lost and Stolen Cards", "product": "cards",
        "owner": "Cards Operations", "countries": ["UK", "DE", "ES"], "default_from": "2024-04-01",
        "purpose": "Explains what happens when a customer reports a card lost or stolen, what a replacement costs and how much the customer can be liable for.",
        "rules": [
            "A card reported lost or stolen is blocked immediately and cannot be unblocked. A replacement card is always issued.",
            "The replacement card fee depends on the account tier:\n- Standard: {cur}{fee_standard}\n- Plus: {cur}{fee_plus}\n- Premier: no fee",
            "Standard delivery takes up to {delivery_days} business days. Express delivery within 2 business days costs {cur}{express_fee} for all tiers.",
            "The customer's liability for unauthorised transactions made before the card was reported is capped at {cur}{liability_cap}, unless the customer acted fraudulently or with gross negligence.",
        ],
        "procedure": [
            "Verify the caller under the Caller Identity Verification policy.",
            "Block the card in the card management system before discussing anything else.",
            "Complete form LC-110 (Lost or Stolen Card Report) and confirm the delivery address on file.",
            "Review the last 10 transactions with the customer and flag any they do not recognise.",
        ],
        "exceptions": [
            "If the card was retained by a BricksterBank ATM, the card is destroyed and a replacement is issued free of charge for all tiers.",
            "Fee waivers for vulnerable customers are covered by the Vulnerable Customers policy.",
        ],
        "escalation": "If the customer reports unrecognised transactions, transfer the call to the Fraud Claims queue after ordering the replacement card.",
        "facts": {
            "UK": {"fee_standard": "7.50", "fee_plus": "5", "delivery_days": "5", "express_fee": "12", "liability_cap": "35"},
            "DE": {"fee_standard": "10", "fee_plus": "6", "delivery_days": "7", "express_fee": "15", "liability_cap": "50"},
            "ES": {"fee_standard": "8", "fee_plus": "4", "delivery_days": "6", "express_fee": "14", "liability_cap": "50"},
        },
        "history": {
            "DE": [(1, "2024-04-01", {}, None),
                   (2, "2027-02-01", {"fee_standard": "8"}, "Standard tier replacement fee reduced from €10 to €8.")],
        },
        "questions": {
            "fee_standard": {"q": "Customer on a Standard account lost their card. What do we charge for the replacement?",
                             "a": "The replacement card fee for a Standard account is {cur}{fee_standard}.", "keys": ["fee_standard"]},
            "fee_plus": {"q": "How much is a replacement card for a Plus account holder?",
                         "a": "The replacement card fee for a Plus account is {cur}{fee_plus}.", "keys": ["fee_plus"]},
            "liability": {"q": "Someone used the card before the customer reported it stolen. What is the most the customer can be liable for?",
                          "a": "Liability for unauthorised transactions made before the card was reported is capped at {cur}{liability_cap}, unless the customer acted fraudulently or with gross negligence.",
                          "keys": ["liability_cap"]},
            "form": {"q": "When do I use an LC-110?", "section": "procedure",
                     "a": "LC-110 is the Lost or Stolen Card Report. It is completed after blocking the card when a customer reports it lost or stolen, together with confirming the delivery address."},
        },
    },
    "fx_fees": {
        "code": "FXF", "title": "Foreign Currency Card Fees", "product": "cards",
        "owner": "Cards Pricing", "countries": ["UK", "DE", "ES"], "default_from": "2024-03-01",
        "purpose": "Lists the fees that apply when a customer uses a card in a currency other than the account currency.",
        "rules": [
            "Card payments in a currency other than the account currency attract a foreign currency fee, calculated on the converted amount:\n- Standard: {fx_standard}%\n- Plus: {fx_plus}%\n- Premier: {fx_premier}",
            "Cash withdrawals at ATMs abroad cost an additional {cur}{atm_abroad_fee} per withdrawal for Standard and Plus accounts. Premier accounts are exempt.",
            "The exchange rate applied is the card scheme reference rate on the day the transaction is settled, not the day of purchase.",
        ],
        "procedure": [
            "Confirm the customer's account tier before quoting a fee.",
            "Explain that the merchant or ATM may offer to charge in the account currency, and that this conversion is set by the merchant, not by the bank.",
            "Point the customer to the fee calculator in the mobile app for an exact amount.",
        ],
        "exceptions": [
            "Refunds from a merchant in a foreign currency are converted at the rate on the day of the refund, so the amount returned can differ from the amount paid.",
        ],
        "escalation": "A customer who disputes the exchange rate applied is referred to Cards Pricing through the pricing queries queue.",
        "facts": {
            "UK": {"fx_standard": "2.75", "fx_plus": "1.50", "fx_premier": "no fee", "atm_abroad_fee": "1.50"},
            "DE": {"fx_standard": "1.75", "fx_plus": "1.00", "fx_premier": "no fee", "atm_abroad_fee": "2.00"},
            "ES": {"fx_standard": "3.00", "fx_plus": "1.50", "fx_premier": "0.50%", "atm_abroad_fee": "2.50"},
        },
        "history": {
            "UK": [(1, "2023-01-01", {"fx_standard": "2.99"}, None),
                   (2, "2025-04-01", {}, "Standard tier fee reduced from 2.99% to 2.75%.")],
            "DE": [(1, "2023-01-01", {"fx_standard": "1.99"}, None),
                   (2, "2025-07-01", {}, "Standard tier fee reduced from 1.99% to 1.75%.")],
        },
        "questions": {
            "fx_standard": {"q": "A customer with a Standard account is going on holiday and asks what we charge when they pay by card in another currency.",
                            "a": "Standard accounts pay a foreign currency fee of {fx_standard}% of the converted amount.", "keys": ["fx_standard"]},
            "fx_plus": {"q": "What is the foreign currency fee on card purchases for Plus accounts?",
                        "a": "Plus accounts pay a foreign currency fee of {fx_plus}% of the converted amount.", "keys": ["fx_plus"]},
            "rate_day": {"q": "Which day's exchange rate do we use for a card purchase abroad: the day of purchase or a later one?",
                         "a": "The card scheme reference rate on the day the transaction is settled, not the day of purchase."},
        },
    },
    "atm_limits": {
        "code": "ATM", "title": "ATM Withdrawal Limits", "product": "cards",
        "owner": "Cards Operations", "countries": ["UK", "DE", "ES"], "default_from": "2024-02-01",
        "purpose": "Defines how much cash a customer can withdraw from ATMs each day and how a temporary increase is granted.",
        "rules": [
            "Daily ATM cash withdrawal limits are set by account tier and reset at midnight local time:\n- Standard: {cur}{limit_standard}\n- Plus: {cur}{limit_plus}\n- Premier: {cur}{limit_premier}",
            "A customer can request a temporary increase of up to twice the tier limit for a maximum of {temp_increase_hours} hours.",
            "Limits apply per customer across all cards on the account, not per card.",
        ],
        "procedure": [
            "Confirm the customer's account tier before quoting a limit.",
            "For a temporary increase, complete form LM-031 (Temporary Limit Increase) and read the scam warning script to the customer.",
            "Confirm the start and end time of the increase to the customer.",
        ],
        "exceptions": [
            "Temporary increases are not available within 30 days of account opening.",
            "Accounts with an active fraud marker cannot have limits increased by the contact centre.",
        ],
        "escalation": "Requests above twice the tier limit are referred to the branch network. The contact centre cannot approve them.",
        "facts": {
            "UK": {"limit_standard": "300", "limit_plus": "500", "limit_premier": "1,000", "temp_increase_hours": "48"},
            "DE": {"limit_standard": "500", "limit_plus": "1,000", "limit_premier": "2,000", "temp_increase_hours": "72"},
            "ES": {"limit_standard": "300", "limit_plus": "600", "limit_premier": "1,500", "temp_increase_hours": "48"},
        },
        "history": {
            "ES": [(1, "2023-09-01", {"limit_standard": "250"}, None),
                   (2, "2025-06-01", {}, "Standard tier daily limit raised from €250 to €300.")],
        },
        "questions": {
            "limit_standard": {"q": "How much cash can a Standard account customer take out of an ATM per day?",
                               "a": "The daily ATM withdrawal limit for a Standard account is {cur}{limit_standard}.", "keys": ["limit_standard"]},
            "limit_premier": {"q": "What is the daily cash machine limit for Premier?",
                              "a": "The daily ATM withdrawal limit for a Premier account is {cur}{limit_premier}.", "keys": ["limit_premier"]},
            "form": {"q": "What is an LM-031 used for?", "section": "procedure",
                     "a": "LM-031 is the Temporary Limit Increase form. The agent completes it, and reads the scam warning script, when a customer asks for a temporary ATM limit increase."},
        },
    },
    "overdraft": {
        "code": "OVD", "title": "Arranged Overdrafts", "product": "accounts",
        "owner": "Lending Products", "countries": ["UK", "DE"], "default_from": "2024-05-01",
        "purpose": "Describes the cost of an arranged overdraft on a current account and what agents can tell customers about it.",
        "rules": [
            "Interest on arranged overdrafts is charged at {ear}% EAR (variable).",
            "An interest-free buffer applies by account tier:\n- Standard: no buffer\n- Plus: {cur}{buffer_plus}\n- Premier: {cur}{buffer_premier}",
            "Total overdraft interest and charges are capped at {cur}{monthly_cap} per monthly statement period.",
            "Payments that would take the account beyond the arranged limit are declined. BricksterBank does not offer unarranged overdrafts and does not charge a declined payment fee.",
        ],
        "procedure": [
            "Check the arranged limit and the current balance.",
            "Explain the interest rate and the monthly cap in plain language.",
            "If the customer shows signs of financial difficulty, follow the Vulnerable Customers policy before discussing a limit increase.",
        ],
        "exceptions": [
            "Student accounts have separate terms and are not covered by this policy.",
        ],
        "escalation": "Requests to increase an arranged overdraft above {cur}{agent_increase_limit} are referred to the Lending Decisions team.",
        "facts": {
            "UK": {"ear": "35.9", "buffer_plus": "100", "buffer_premier": "500", "monthly_cap": "20", "agent_increase_limit": "1,000"},
            "DE": {"ear": "10.9", "buffer_plus": "150", "buffer_premier": "750", "monthly_cap": "25", "agent_increase_limit": "1,500"},
        },
        "history": {
            "UK": [(1, "2024-05-01", {}, None),
                   (2, "2027-02-01", {"ear": "34.5"}, "Arranged overdraft rate reduced from 35.9% EAR to 34.5% EAR.")],
        },
        "questions": {
            "ear": {"q": "What interest rate do we charge on an arranged overdraft?",
                    "a": "Arranged overdraft interest is charged at {ear}% EAR (variable).", "keys": ["ear"]},
            "buffer_plus": {"q": "Is there an interest-free amount on the overdraft for a Plus account, and how much is it?",
                            "a": "Yes. Plus accounts have an interest-free buffer of {cur}{buffer_plus}.", "keys": ["buffer_plus"]},
            "cap": {"q": "What is the most a customer can be charged in overdraft interest and charges in a single statement period?",
                    "a": "Total overdraft interest and charges are capped at {cur}{monthly_cap} per monthly statement period.", "keys": ["monthly_cap"]},
        },
    },
    "intl_transfers": {
        "code": "TRF", "title": "International Payments", "product": "payments",
        "owner": "Payments Operations", "countries": ["UK", "DE", "ES"], "default_from": "2024-02-01",
        "purpose": "Covers the fees, cut-off times and limits for outgoing international payments.",
        "rules": [
            "Outgoing SWIFT payments cost {cur}{swift_fee_online} when made in online banking and {cur}{swift_fee_phone} when made by phone with an agent.",
            "{sepa_rule}",
            "Payments submitted before {cutoff_time} {cutoff_tz} on a business day are sent the same day. Later payments are sent on the next business day.",
            "The daily limit for international payments in online banking is {cur}{daily_limit}. Higher amounts require a call-back verification by the Payments Verification team.",
        ],
        "procedure": [
            "Confirm the beneficiary name, the IBAN or account number and the BIC.",
            "Read the payment scam warning script before submitting any payment to a new beneficiary.",
            "Quote the fee and the expected send date before the customer confirms.",
        ],
        "exceptions": [
            "Payments to countries on the restricted destinations list are blocked and must not be attempted by phone.",
        ],
        "escalation": "Recall requests for a payment that has already been sent go to the Payments Investigations queue using form PY-77 (Payment Recall Request).",
        "facts": {
            "UK": {"swift_fee_online": "15", "swift_fee_phone": "25", "cutoff_time": "14:30", "cutoff_tz": "London time", "daily_limit": "25,000",
                   "sepa_rule": "SEPA payments in euro are charged at the same rate as SWIFT payments."},
            "DE": {"swift_fee_online": "12", "swift_fee_phone": "20", "cutoff_time": "15:00", "cutoff_tz": "CET", "daily_limit": "50,000",
                   "sepa_rule": "SEPA payments in euro are free of charge."},
            "ES": {"swift_fee_online": "18", "swift_fee_phone": "28", "cutoff_time": "13:30", "cutoff_tz": "CET", "daily_limit": "20,000",
                   "sepa_rule": "SEPA payments in euro are free of charge."},
        },
        "history": {
            "UK": [(1, "2024-02-01", {}, None),
                   (2, "2027-02-01", {"swift_fee_online": "12"}, "Online SWIFT fee reduced from £15 to £12.")],
        },
        "questions": {
            "fee_online": {"q": "What does it cost to send a SWIFT payment from online banking?",
                           "a": "An outgoing SWIFT payment made in online banking costs {cur}{swift_fee_online}.", "keys": ["swift_fee_online"]},
            "cutoff": {"q": "Until what time can an international payment be submitted and still go out the same day?",
                       "a": "Payments submitted before {cutoff_time} {cutoff_tz} on a business day are sent the same day.", "keys": ["cutoff_time"]},
            "limit": {"q": "What is the maximum a customer can send abroad per day in online banking before we need a call-back?",
                      "a": "The daily online banking limit for international payments is {cur}{daily_limit}. Higher amounts require a call-back verification by the Payments Verification team.",
                      "keys": ["daily_limit"]},
            "form": {"q": "What is a PY-77?", "section": "escalation",
                     "a": "PY-77 is the Payment Recall Request form, used to send a recall request for a payment that has already been sent to the Payments Investigations queue."},
        },
    },
    "account_closure": {
        "code": "CLS", "title": "Current Account Closure", "product": "accounts",
        "owner": "Account Servicing", "countries": ["UK", "DE", "ES"], "default_from": "2024-03-01",
        "purpose": "Explains how a current account is closed at the customer's request and what charges can apply.",
        "rules": [
            "A customer can close a current account at any time. Closure is completed within {closure_days} business days of the request.",
            "{early_fee_rule}",
            "An account with no customer-initiated activity for {dormant_months} months is classified as dormant and must be reactivated in branch before it can be closed by phone.",
            "Any remaining balance is paid to an account nominated by the customer. Balances under {cur}{min_payout} can be donated to charity at the customer's request.",
        ],
        "procedure": [
            "Check for pending card transactions, direct debits and standing orders.",
            "Complete form AC-415 (Account Closure Request).",
            "Confirm where the remaining balance should be paid.",
        ],
        "exceptions": [
            "Joint accounts need the consent of all account holders.",
            "Accounts with an overdrawn balance cannot be closed until the balance is repaid.",
        ],
        "escalation": "Closure requests linked to a complaint are handled by Customer Relations.",
        "facts": {
            "UK": {"closure_days": "10", "dormant_months": "24", "min_payout": "1",
                   "early_fee_rule": "There is no fee for closing an account, regardless of how long it has been open.",
                   "early_fee_answer": "No. There is no fee for closing an account, regardless of how long it has been open."},
            "DE": {"closure_days": "14", "dormant_months": "36", "min_payout": "2", "early_fee": "25", "early_months": "6",
                   "early_fee_rule": "A fee of {cur}{early_fee} applies if the account is closed within {early_months} months of opening.",
                   "early_fee_answer": "Yes. A fee of {cur}{early_fee} applies because the account is being closed within {early_months} months of opening."},
            "ES": {"closure_days": "15", "dormant_months": "20", "min_payout": "1", "early_fee": "30", "early_months": "12",
                   "early_fee_rule": "A fee of {cur}{early_fee} applies if the account is closed within {early_months} months of opening.",
                   "early_fee_answer": "Yes. A fee of {cur}{early_fee} applies because the account is being closed within {early_months} months of opening."},
        },
        "history": {
            "DE": [(1, "2023-03-01", {"early_fee": "40"}, None),
                   (2, "2025-10-01", {}, "Early closure fee reduced from €40 to €25.")],
        },
        "questions": {
            "early_fee": {"q": "The customer opened the account three months ago and now wants to close it. Is there a charge?",
                          "a": "{early_fee_answer}", "keys": {"UK": [], "DE": ["early_fee"], "ES": ["early_fee"]}},
            "dormant": {"q": "After how long without activity is an account treated as dormant?",
                        "a": "An account with no customer-initiated activity for {dormant_months} months is classified as dormant.", "keys": ["dormant_months"]},
        },
    },
    "fraud_claims": {
        "code": "FRD", "title": "Unauthorised Transactions and Fraud Claims", "product": "fraud",
        "owner": "Fraud Operations", "countries": ["UK", "DE", "ES"], "default_from": "2024-01-10",
        "purpose": "Sets out how a claim for a transaction the customer did not authorise is logged, refunded and investigated.",
        "rules": [
            "A customer must report an unauthorised transaction without undue delay and no later than 13 months after the date of the transaction.",
            "An unauthorised transaction is refunded by the end of the {refund_days_text} after the claim is logged, unless there are reasonable grounds to suspect fraud by the customer.",
            "Claims above {cur}{review_threshold} are reviewed by Fraud Investigations before the refund is released.",
            "The bank never asks a customer to move money to a safe account. An agent who hears about such a request treats it as a scam in progress.",
        ],
        "procedure": [
            "Block the affected card or the online banking access.",
            "Complete form FR-17 (Fraud Claim) with the list of disputed transactions.",
            "Tell the customer the refund timeline and that Fraud Investigations may contact them.",
            "Never ask the customer for a full PIN, a password or a one-time passcode.",
        ],
        "exceptions": [
            "Authorised push payment scams, where the customer made the payment themselves, are handled under the scam reimbursement process and not under this policy.",
        ],
        "escalation": "If the customer is on the line with a suspected scammer or is under duress, use the Fraud Hotline warm transfer immediately.",
        "facts": {
            "UK": {"refund_days_text": "next business day", "review_threshold": "5,000"},
            "DE": {"refund_days_text": "next business day", "review_threshold": "7,500"},
            "ES": {"refund_days_text": "second business day", "review_threshold": "5,000"},
        },
        "history": {
            "DE": [(1, "2023-05-01", {"review_threshold": "5,000"}, None),
                   (2, "2025-08-01", {}, "Fraud Investigations review threshold raised from €5,000 to €7,500.")],
        },
        "questions": {
            "threshold": {"q": "From what claim amount does Fraud Investigations have to review an unauthorised transaction claim before we refund?",
                          "a": "Claims above {cur}{review_threshold} are reviewed by Fraud Investigations before the refund is released.", "keys": ["review_threshold"]},
            "window": {"q": "A customer has only just noticed a card payment from last year that they do not recognise. How late can an unauthorised transaction be reported?",
                       "a": "An unauthorised transaction must be reported without undue delay and no later than 13 months after the date of the transaction.", "keys": ["13"]},
            "refund_when": {"q": "How fast do we refund an unauthorised transaction after the claim is logged?",
                            "a": "By the end of the {refund_days_text} after the claim is logged, unless there are reasonable grounds to suspect fraud by the customer."},
            "form": {"q": "What is form FR-17?", "section": "procedure",
                     "a": "FR-17 is the Fraud Claim form. The agent completes it with the list of disputed transactions when a customer reports unauthorised transactions."},
        },
    },
    "mortgage_erc": {
        "code": "MTG", "title": "Mortgage Early Repayment", "product": "mortgages",
        "owner": "Mortgage Servicing", "countries": ["UK", "DE"], "default_from": "2024-06-01",
        "purpose": "Explains the charge for repaying a fixed-rate mortgage early and how much a customer can overpay without a charge.",
        "rules": [
            "An early repayment charge (ERC) applies when a fixed-rate mortgage is repaid in full or in part before the end of the fixed-rate period:\n{erc_schedule}",
            "A customer can overpay up to {overpay_pct}% of the outstanding balance each calendar year without an early repayment charge.",
            "A redemption statement is valid for {statement_days} days from the date of issue.",
        ],
        "procedure": [
            "Confirm the mortgage product and the end date of the fixed-rate period.",
            "Request a redemption statement through form MG-300 (Redemption Statement Request). Do not quote a settlement figure verbally.",
            "Explain the overpayment allowance before the customer decides.",
        ],
        "exceptions": [
            "No early repayment charge applies when the mortgage is repaid following the death of a borrower.",
        ],
        "escalation": "Disputes about an early repayment charge that has already been applied are referred to the Mortgage Servicing team.",
        "facts": {
            "UK": {"overpay_pct": "10", "statement_days": "30",
                   "erc_schedule": "- In year 1 of the fixed-rate period: 3% of the amount repaid\n- In year 2: 2%\n- In year 3: 1%\n- After the fixed-rate period: no charge"},
            "DE": {"overpay_pct": "5", "statement_days": "14",
                   "erc_schedule": "- More than 12 months of the fixed-rate period remaining: 1% of the amount repaid\n- 12 months or less remaining: 0.5%\n- After the fixed-rate period: no charge"},
        },
        "questions": {
            "overpay": {"q": "How much can a mortgage customer overpay each year without being charged?",
                        "a": "A customer can overpay up to {overpay_pct}% of the outstanding balance each calendar year without an early repayment charge.", "keys": ["overpay_pct"]},
            "statement": {"q": "How long is a mortgage redemption statement valid for?",
                          "a": "A redemption statement is valid for {statement_days} days from the date of issue.", "keys": ["statement_days"]},
        },
    },
    "complaints": {
        "code": "CMP", "title": "Complaint Handling", "product": "service",
        "owner": "Customer Relations", "countries": ["UK", "DE", "ES"], "default_from": "2024-01-02",
        "purpose": "Defines what counts as a complaint, the deadlines for responding and where the customer can go if they remain dissatisfied.",
        "rules": [
            "Every expression of dissatisfaction is logged as a complaint, even if it is resolved on the call.",
            "A written acknowledgement is sent within {ack_days} business days.",
            "A final response is issued within {final_response} of the complaint being received.",
            "If the customer remains dissatisfied, they can refer the complaint to {ombudsman} within {referral_window} of the final response.",
        ],
        "procedure": [
            "Log the complaint in the complaints system before ending the call, with a summary in the customer's own words.",
            "Try to resolve it on the call. A complaint resolved within 3 business days is closed with a summary resolution letter.",
            "Never discourage a customer from complaining.",
        ],
        "exceptions": [
            "Complaints about payment services have a shorter final response deadline of 15 business days in all countries.",
        ],
        "escalation": "Complaints that mention legal action, the regulator or the media go straight to Customer Relations.",
        "facts": {
            "UK": {"ack_days": "5", "final_response": "8 weeks", "ombudsman": "the Financial Ombudsman Service", "referral_window": "6 months"},
            "DE": {"ack_days": "3", "final_response": "6 weeks", "ombudsman": "the Ombudsman of the German private banks", "referral_window": "12 months"},
            "ES": {"ack_days": "2", "final_response": "1 month", "ombudsman": "the Banco de España Claims Service", "referral_window": "12 months"},
        },
        "history": {
            "ES": [(1, "2023-02-01", {"final_response": "2 months"}, None),
                   (2, "2025-12-01", {}, "Final response deadline shortened from 2 months to 1 month.")],
        },
        "questions": {
            "final": {"q": "How long do we have to send the final response to a complaint?",
                      "a": "A final response is issued within {final_response} of the complaint being received. Complaints about payment services have a shorter deadline of 15 business days."},
            "ombudsman": {"q": "The customer is not happy with our final response. Where can they take the complaint next?",
                          "a": "They can refer the complaint to {ombudsman} within {referral_window} of the final response."},
        },
    },
    "kyc_refresh": {
        "code": "KYC", "title": "Customer Identity Refresh", "product": "compliance",
        "owner": "Financial Crime Compliance", "countries": ["UK", "DE", "ES"], "default_from": "2024-07-01",
        "purpose": "Explains how often customer identity information is re-verified and which documents are accepted.",
        "rules": [
            "Customer identity information is re-verified on a schedule set by the customer's risk rating:\n- Standard risk: every {refresh_standard} years\n- High risk: every {refresh_high}",
            "Proof of address must be dated within the last {address_months} months.",
            "Accepted identity documents are a valid passport, a national identity card or a photocard driving licence. Expired documents are not accepted.",
            "If the refresh is not completed within {grace_days} days of the first request, outgoing payments are restricted until it is completed.",
        ],
        "procedure": [
            "Never tell the customer their risk rating.",
            "Explain which documents are needed and that they can be uploaded in the mobile app.",
            "Record the request date. The grace period starts from the first request.",
        ],
        "exceptions": [
            "Customers with a registered power of attorney follow the Third-Party Access policy for document submission.",
        ],
        "escalation": "Questions about why a customer is rated high risk are referred to Financial Crime Compliance. Agents do not discuss the rating.",
        "facts": {
            "UK": {"refresh_standard": "5", "refresh_high": "12 months", "address_months": "3", "grace_days": "60"},
            "DE": {"refresh_standard": "7", "refresh_high": "24 months", "address_months": "6", "grace_days": "90"},
            "ES": {"refresh_standard": "5", "refresh_high": "12 months", "address_months": "3", "grace_days": "45"},
        },
        "questions": {
            "address": {"q": "How recent does a proof of address have to be?",
                        "a": "Proof of address must be dated within the last {address_months} months.", "keys": ["address_months"]},
            "grace": {"q": "What happens if the customer does not complete the identity refresh, and after how many days?",
                      "a": "If the refresh is not completed within {grace_days} days of the first request, outgoing payments are restricted until it is completed.",
                      "keys": ["grace_days"]},
            "refresh_standard": {"q": "How often do we re-verify identity for a standard-risk customer?",
                                 "a": "Standard-risk customers are re-verified every {refresh_standard} years.", "keys": ["refresh_standard"]},
        },
    },
    "goodwill_refunds": {
        "code": "GWR", "title": "Fee Refunds and Goodwill Payments", "product": "service",
        "owner": "Customer Relations", "countries": ["UK", "DE", "ES"], "default_from": "2024-01-02",
        "purpose": "Sets the limits within which contact centre staff can refund fees or make a goodwill payment.",
        "rules": [
            "Authority to refund fees or make a goodwill payment depends on the role:\n- Contact centre agent: up to {cur}{agent_limit} per case\n- Team leader: up to {cur}{leader_limit} per case\n- Above the team leader limit: Customer Relations only",
            "A customer can receive at most {max_per_year} goodwill payments in any rolling 12-month period without Customer Relations approval.",
            "Every refund or goodwill payment is recorded with reason code GW-02 and a free-text justification.",
            "A goodwill payment is never offered in exchange for the customer withdrawing a complaint.",
        ],
        "procedure": [
            "Check the customer's goodwill history for the last 12 months.",
            "If the amount is within your limit, apply it and record reason code GW-02.",
            "If it is above your limit, request approval from a team leader in the approvals queue before promising anything to the customer.",
        ],
        "exceptions": [
            "Refunds of fees charged in error by the bank are not goodwill and do not count towards the annual maximum.",
        ],
        "escalation": "Amounts above the team leader limit are referred to Customer Relations, who respond within 3 business days.",
        "facts": {
            "UK": {"agent_limit": "50", "leader_limit": "250", "max_per_year": "3"},
            "DE": {"agent_limit": "40", "leader_limit": "200", "max_per_year": "2"},
            "ES": {"agent_limit": "30", "leader_limit": "150", "max_per_year": "2"},
        },
        "history": {
            "UK": [(1, "2023-04-01", {"agent_limit": "30"}, None),
                   (2, "2025-05-01", {}, "Agent authority raised from £30 to £50 per case.")],
            "ES": [(1, "2023-04-01", {"agent_limit": "25"}, None),
                   (2, "2025-05-01", {}, "Agent authority raised from €25 to €30 per case.")],
        },
        "questions": {
            "agent_limit": {"q": "How much can I refund as goodwill on my own authority, without asking a team leader?",
                            "a": "A contact centre agent can refund or pay goodwill of up to {cur}{agent_limit} per case.", "keys": ["agent_limit"]},
            "leader_limit": {"q": "What is the maximum a team leader can approve for a goodwill payment?",
                             "a": "A team leader can approve up to {cur}{leader_limit} per case. Anything above that goes to Customer Relations.", "keys": ["leader_limit"]},
            # needs two sections: the limit is in "rules", the approval step in "procedure"
            "applied": {"q": "The customer wants a refund of fees that is above my limit but below the team leader's limit. What do I do?",
                        "a": "Request approval from a team leader in the approvals queue before promising anything to the customer. A team leader can approve up to {cur}{leader_limit} per case.",
                        "keys": ["leader_limit"]},
            "code": {"q": "What is reason code GW-02 for?",
                     "a": "GW-02 is the reason code recorded, with a free-text justification, for every fee refund or goodwill payment."},
        },
    },
    "bereavement": {
        "code": "BRV", "title": "Bereavement and Deceased Customer Accounts", "product": "service",
        "owner": "Bereavement Support", "countries": ["UK", "DE", "ES"], "default_from": "2024-02-15",
        "purpose": "Explains what happens to accounts when a customer dies and how agents support the person who calls.",
        "rules": [
            "When the bank is told that a customer has died, sole accounts are frozen immediately. Joint accounts pass to the surviving account holder and stay open.",
            "Funds are released without a grant of probate, or the local equivalent court document, when the total held with the bank is {cur}{small_estate} or less.",
            "Funeral costs can be paid directly to the funeral director from the frozen account on presentation of the invoice, up to {cur}{funeral_limit}.",
            "No fees or interest are charged on the deceased customer's accounts from the date of notification.",
        ],
        "procedure": [
            "Offer condolences and do not ask the caller to repeat information they have already given.",
            "Record the notification and request a copy of the death certificate.",
            "Transfer the case to the Bereavement Support team, who call back within {callback_days} business days.",
            "Do not discuss balances with the caller until their authority has been confirmed.",
        ],
        "exceptions": [
            "Accounts held in trust and business accounts are handled by the Specialist Estates team.",
        ],
        "escalation": "If the caller is in financial hardship because the account is frozen, flag the case as urgent to Bereavement Support for a same-day call-back.",
        "facts": {
            "UK": {"small_estate": "30,000", "funeral_limit": "5,000", "callback_days": "2"},
            "DE": {"small_estate": "20,000", "funeral_limit": "4,000", "callback_days": "3"},
            "ES": {"small_estate": "15,000", "funeral_limit": "3,500", "callback_days": "2"},
        },
        "questions": {
            "small_estate": {"q": "Up to what total balance do we release a deceased customer's funds without probate?",
                             "a": "Funds are released without a grant of probate when the total held with the bank is {cur}{small_estate} or less.", "keys": ["small_estate"]},
            "funeral": {"q": "Can the funeral bill be paid from the deceased customer's frozen account, and is there a maximum?",
                        "a": "Yes. Funeral costs can be paid directly to the funeral director on presentation of the invoice, up to {cur}{funeral_limit}.", "keys": ["funeral_limit"]},
        },
    },
    "direct_debit_refunds": {
        "code": "DDR", "title": "Direct Debit Refunds", "product": "payments",
        "owner": "Payments Operations", "countries": ["UK", "DE", "ES"], "default_from": "2024-03-15",
        "purpose": "Explains when a customer can reclaim a Direct Debit payment and how the agent raises the claim.",
        "rules": [
            "{dd_rule_1}",
            "{dd_rule_2}",
            "Reclaims above {cur}{dd_review_amount} are checked by the Payments Operations team before the refund is credited.",
            "Refunds are credited to the account by the end of the next business day after the claim is accepted.",
        ],
        "procedure": [
            "Identify the Direct Debit and the collection date.",
            "Complete form DD-52 (Direct Debit Indemnity Claim).",
            "Cancel the mandate if the customer asks. A refund does not cancel future collections automatically.",
        ],
        "exceptions": [
            "{dd_exception}",
        ],
        "escalation": "If the same organisation has collected in error more than twice, raise it with Payments Operations.",
        "facts": {
            "UK": {"dd_review_amount": "10,000",
                   "dd_rule_1": "Under the Direct Debit Guarantee, a customer is entitled to a full and immediate refund of any Direct Debit payment taken in error. There is no time limit for claiming.",
                   "dd_rule_2": "The refund is claimed from the customer's own bank, not from the organisation that collected the payment.",
                   "dd_exception": "A refund under the Guarantee does not settle any underlying debt that the customer owes to the organisation.",
                   "dd_time_answer": "There is no time limit. Under the Direct Debit Guarantee the customer is entitled to a full and immediate refund of a payment taken in error."},
            "DE": {"dd_review_amount": "5,000",
                   "dd_rule_1": "A customer can reclaim an authorised SEPA Direct Debit within 8 weeks of the debit date without giving a reason.",
                   "dd_rule_2": "An unauthorised SEPA Direct Debit, where no valid mandate exists, can be reclaimed up to 13 months after the debit date.",
                   "dd_exception": "Business-to-business (B2B) SEPA Direct Debits cannot be reclaimed once they have been debited.",
                   "dd_time_answer": "An authorised SEPA Direct Debit can be reclaimed within 8 weeks of the debit date without giving a reason. An unauthorised one, where no valid mandate exists, can be reclaimed up to 13 months after the debit date."},
            "ES": {"dd_review_amount": "3,000",
                   "dd_rule_1": "A customer can reclaim an authorised SEPA Direct Debit within 8 weeks of the debit date without giving a reason.",
                   "dd_rule_2": "An unauthorised SEPA Direct Debit, where no valid mandate exists, can be reclaimed up to 13 months after the debit date.",
                   "dd_exception": "Business-to-business (B2B) SEPA Direct Debits cannot be reclaimed once they have been debited.",
                   "dd_time_answer": "An authorised SEPA Direct Debit can be reclaimed within 8 weeks of the debit date without giving a reason. An unauthorised one, where no valid mandate exists, can be reclaimed up to 13 months after the debit date."},
        },
        "questions": {
            "time_limit": {"q": "How long after a direct debit was collected can the customer still claim a refund?",
                           "a": "{dd_time_answer}", "keys": {"UK": [], "DE": ["13"], "ES": ["13"]}},
            "review": {"q": "From what amount is a direct debit reclaim checked by Payments Operations before we credit it?",
                       "a": "Reclaims above {cur}{dd_review_amount} are checked by Payments Operations before the refund is credited.", "keys": ["dd_review_amount"]},
            "form": {"q": "What is a DD-52?", "section": "procedure",
                     "a": "DD-52 is the Direct Debit Indemnity Claim form, completed by the agent to raise a Direct Debit refund claim."},
        },
    },
}

# COMMAND ----------

# DBTITLE 1,Policy definitions (group-wide)
# Group policies apply in every country, so retrieval has to keep them in scope
# whatever the agent's country is.
TOPICS.update({
    "data_subject_access": {
        "code": "DSR", "title": "Data Subject Access Requests", "product": "data protection",
        "owner": "Data Protection Office", "countries": ["GLOBAL"], "default_from": "2024-01-02",
        "purpose": "Explains how a customer's request for a copy of their personal data is logged and who fulfils it.",
        "rules": [
            "A customer can ask for a copy of the personal data the bank holds about them. The request can be made verbally or in writing, and no specific form of words is required.",
            "The bank responds within one calendar month of receiving the request. The deadline can be extended by up to two further months for complex requests, and the customer must be told about the extension within the first month.",
            "The first copy is free of charge.",
            "The request is only fulfilled after the requester's identity has been verified.",
        ],
        "procedure": [
            "Log the request the same day using form DP-01 (Data Subject Request). The one-month clock starts on the day of the call.",
            "Do not attempt to gather the data yourself.",
            "Give the customer the reference number.",
        ],
        "exceptions": [
            "Requests made by a third party on behalf of the customer follow the Third-Party Access policy.",
        ],
        "escalation": "All requests are fulfilled by the Data Protection Office. Questions about progress go to the DPO queue.",
        "facts": {"GLOBAL": {}},
        "questions": {
            "deadline": {"q": "A customer asks for a copy of all the data we hold on them. How long do we have to respond?",
                         "a": "One calendar month from receiving the request. It can be extended by up to two further months for complex requests, and the customer must be told within the first month."},
            "form": {"q": "What is a DP-01, and when does the clock start?", "section": "procedure",
                     "a": "DP-01 is the Data Subject Request form. The agent logs the request with it the same day, and the one-month clock starts on the day of the call."},
        },
    },
    "caller_verification": {
        "code": "IDV", "title": "Caller Identity Verification", "product": "security",
        "owner": "Fraud Operations", "countries": ["GLOBAL"], "default_from": "2023-01-02",
        "purpose": "Defines how a caller is verified before an agent discusses or changes anything on an account.",
        "rules": [
            "A caller is verified by correctly answering {idv_required} of {idv_pool} security questions selected at random by the system.",
            "After {idv_fail} failed verification attempts in 24 hours, telephone banking access is locked and can only be restored in branch or through the mobile app.",
            "Agents never ask for a full PIN, a full password or a one-time passcode.",
            "Verification is repeated before any change of contact details, regardless of earlier verification on the same call.",
        ],
        "procedure": [
            "Start verification before confirming that an account exists.",
            "Use only the questions offered by the system. Do not improvise questions.",
            "If verification fails, explain how access can be restored without revealing which answer was wrong.",
        ],
        "exceptions": [
            "Callers reporting a lost or stolen card can have the card blocked without full verification. No other action is taken until they are verified.",
        ],
        "escalation": "If the caller appears to be coached or under pressure from someone else, use the Fraud Hotline warm transfer.",
        "facts": {"GLOBAL": {"idv_required": "3", "idv_pool": "5", "idv_fail": "3"}},
        "history": {
            "GLOBAL": [(1, "2023-01-02", {"idv_fail": "5"}, None),
                       (2, "2025-03-01", {}, "Lock-out threshold lowered from 5 to 3 failed attempts in 24 hours.")],
        },
        "questions": {
            "how_many": {"q": "How many security questions does a caller have to get right before I can talk about the account?",
                         "a": "The caller must correctly answer {idv_required} of {idv_pool} security questions selected at random by the system.", "keys": ["idv_required"]},
            "fail": {"q": "How many failed security attempts before phone banking gets locked?",
                     "a": "After {idv_fail} failed verification attempts in 24 hours, telephone banking access is locked. It can only be restored in branch or through the mobile app.",
                     "keys": ["idv_fail"]},
        },
    },
    "vulnerable_customers": {
        "code": "VUL", "title": "Vulnerable Customers", "product": "service",
        "owner": "Customer Relations", "countries": ["GLOBAL"], "default_from": "2024-01-02",
        "purpose": "Helps agents recognise and support customers whose circumstances make them more likely to suffer harm.",
        "rules": [
            "A customer is treated as potentially vulnerable when they disclose, or the agent reasonably suspects, a health condition, a life event such as bereavement or job loss, low financial resilience or low capability.",
            "With the customer's consent, a support marker is added to the profile so that they do not have to explain their circumstances again.",
            "Collections activity is paused for {breathing_days} days when a customer discloses financial difficulty linked to a vulnerability.",
            "Fee waivers for vulnerable customers do not count towards goodwill limits.",
        ],
        "procedure": [
            "Listen and do not diagnose.",
            "Ask for explicit consent before recording health information.",
            "Offer a referral to the Specialist Support team, who call back within 1 business day.",
        ],
        "exceptions": [
            "If the customer is at immediate risk of harm, follow the emergency procedure instead of this policy.",
        ],
        "escalation": "Cases involving suspected financial abuse by a third party are referred to the Safeguarding team.",
        "facts": {"GLOBAL": {"breathing_days": "30"}},
        "questions": {
            "pause": {"q": "The customer tells me they have lost their job and cannot keep up with repayments because of a health condition. For how long do we pause collections?",
                      "a": "Collections activity is paused for {breathing_days} days when a customer discloses financial difficulty linked to a vulnerability.", "keys": ["breathing_days"]},
        },
    },
    "third_party_access": {
        "code": "TPA", "title": "Third-Party Access and Power of Attorney", "product": "service",
        "owner": "Account Servicing", "countries": ["GLOBAL"], "default_from": "2024-01-02",
        "purpose": "Sets out when an agent may discuss an account with someone other than the account holder.",
        "rules": [
            "Agents discuss an account only with the account holder or with a third party registered on the account.",
            "Registering a power of attorney takes up to {poa_days} business days from receipt of the certified document.",
            "A one-off verbal consent from the verified account holder allows the agent to speak to a third party for the duration of that call only.",
            "A registered attorney has the same access as the account holder unless the document restricts it.",
        ],
        "procedure": [
            "Check the third-party register on the customer profile.",
            "To register a power of attorney, complete form TP-09 (Third-Party Mandate) and tell the caller how to send the certified document.",
            "Do not confirm or deny that an account exists to an unregistered third party.",
        ],
        "exceptions": [
            "Notifications of a customer's death follow the Bereavement and Deceased Customer Accounts policy.",
        ],
        "escalation": "Disputes between attorneys, or doubts about the validity of a document, are referred to the Legal Operations team.",
        "facts": {"GLOBAL": {"poa_days": "5"}},
        "questions": {
            "poa": {"q": "How long does it take to register a power of attorney on an account?",
                    "a": "Up to {poa_days} business days from receipt of the certified document.", "keys": ["poa_days"]},
            "verbal": {"q": "The account holder is on the call and wants me to talk to their daughter about the account. Is that allowed?",
                       "a": "Yes. A one-off verbal consent from the verified account holder allows the agent to speak to a third party for the duration of that call only."},
        },
    },
})

# COMMAND ----------

# DBTITLE 1,Rendering documents from the definitions
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def long_date(iso):
    y, m, d = iso.split("-")
    return "%d %s %s" % (int(d), MONTHS[int(m) - 1], y)


def versions_of(topic, country):
    """[(version, effective_from, overrides, change_note)], oldest first."""
    t = TOPICS[topic]
    return t.get("history", {}).get(country) or [(1, t["default_from"], {}, None)]


def facts_of(topic, country, version):
    facts = dict(TOPICS[topic]["facts"].get(country, {}))
    for v, _eff, overrides, _note in versions_of(topic, country):
        if v == version:
            facts.update(overrides)
    facts["cur"] = COUNTRIES[country]["cur"]
    return facts


def fill(template, facts):
    """Fill placeholders. Run twice because a text fact can itself contain placeholders."""
    return template.format(**facts).format(**facts)


def policy_id_of(topic, country):
    return "POL-%s-%s" % ("GRP" if country == "GLOBAL" else country, TOPICS[topic]["code"])


def version_valid_on(topic, country, as_of=AS_OF):
    """The version in force on a date: the latest one whose effective date has passed.
    ISO dates compare correctly as strings."""
    live = [v for v, eff, _o, _n in versions_of(topic, country) if eff <= as_of]
    return max(live) if live else None


def render_document(topic, country, version):
    t = TOPICS[topic]
    facts = facts_of(topic, country, version)
    eff_from, note = [(e, n) for v, e, _o, n in versions_of(topic, country) if v == version][0]
    pid = policy_id_of(topic, country)
    doc_id = "%s-v%d" % (pid, version)
    control = "Policy %s, version %d. Effective from %s. Owner: %s. Reviewed annually." % (
        pid, version, long_date(eff_from), t["owner"])
    if note:
        control += " This version replaces version %d. Summary of change: %s" % (version - 1, note)
    bodies = {
        "purpose": t["purpose"],
        "rules": "\n\n".join("2.%d %s" % (i, fill(r, facts)) for i, r in enumerate(t["rules"], 1)),
        "procedure": "\n".join("%d. %s" % (i, fill(s, facts)) for i, s in enumerate(t["procedure"], 1)),
        "exceptions": "\n\n".join("4.%d %s" % (i, fill(e, facts)) for i, e in enumerate(t["exceptions"], 1)),
        "escalation": fill(t["escalation"], facts),
        "control": control,
    }
    # The file carries effective_from only. A document does not know when it was
    # superseded: effective_to is derived in the pipeline from the next version.
    front = ["---", "doc_id: " + doc_id, "policy_id: " + pid, "title: " + t["title"],
             "country: " + country, "product: " + t["product"], "owner: " + t["owner"],
             "version: %d" % version, "effective_from: " + eff_from, "---"]
    lines = front + ["# %s (%s)" % (t["title"], COUNTRIES[country]["name"]), ""]
    for key, heading in SECTIONS:
        lines += ["## " + heading, "", bodies[key], ""]
    return {
        "doc_id": doc_id, "policy_id": pid, "topic": topic, "title": t["title"], "country": country,
        "product": t["product"], "owner": t["owner"], "version": version, "effective_from": eff_from,
        "sections": bodies, "markdown": "\n".join(lines),
    }


def build_documents():
    docs = []
    for topic, t in TOPICS.items():
        for country in t["countries"]:
            for version, _eff, _o, _n in versions_of(topic, country):
                docs.append(render_document(topic, country, version))
    return docs

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Landing zone
# MAGIC
# MAGIC The files are written to a Unity Catalog volume, one folder per country. In production this is the SharePoint library, ingested with the Lakeflow Connect SharePoint connector.

# COMMAND ----------

# DBTITLE 1,Write the policy files to the volume
import os
import shutil

DOCS = build_documents()

shutil.rmtree(LANDING, ignore_errors=True)   # full rebuild, so that Run all is repeatable
for d in DOCS:
    folder = f"{LANDING}/{d['country']}"
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/{d['doc_id']}.md", "w", encoding="utf-8") as f:
        f.write(d["markdown"])

print(f"wrote {len(DOCS)} policy files to {LANDING}")
print()
print(DOCS[0]["markdown"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Bronze, silver and chunks

# COMMAND ----------

# DBTITLE 1,Bronze: read the files as they are
from pyspark.sql import functions as F, Window

bronze = (
    spark.read.format("binaryFile")
    .option("recursiveFileLookup", "true")
    .option("pathGlobFilter", "*.md")
    .load(LANDING)
    .select(
        F.col("path").alias("source_path"),
        F.col("modificationTime").alias("file_modified_at"),
        F.col("length").alias("size_bytes"),
        F.decode(F.col("content"), "UTF-8").alias("content"),
    )
    .withColumn("ingested_at", F.current_timestamp())
)
bronze.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.bronze_policy_files")
spark.sql(f"COMMENT ON TABLE {FQ}.bronze_policy_files IS 'Policy files exactly as landed from the document library. One row per file.'")
print("bronze rows:", spark.table(f"{FQ}.bronze_policy_files").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Silver: a document does not know that it has been superseded
# MAGIC
# MAGIC The file carries `effective_from` only. Nobody edits version 1 when version 2 is published, so the end of a version's life has to be **derived**: it is the `effective_from` of the next version of the same policy. This is a type 2 history built with one window function.
# MAGIC
# MAGIC `status_today` is for reporting only. Retrieval never filters on it, because a stored flag goes stale at midnight on the day a new version takes effect. Retrieval filters on the two dates instead.

# COMMAND ----------

# DBTITLE 1,Silver: parse metadata and derive validity intervals
# Rough edge, kept visible. The first version of this cell read a front matter field with
#     (?m)^version:[ \t]*(.*)$
# and the cast to int failed with CAST_INVALID_INPUT: the captured value was "1" plus the
# rest of the file, not the rest of the line. The probe below runs that same pattern on this
# runtime three ways, so the behaviour is on record and not just in my notes. The pattern in
# use now names the line end explicitly and does not depend on how "." and "$" are treated.
OLD_PATTERN = r"(?m)^version:[ \t]*(.*)$"
bronze_t = spark.table(f"{FQ}.bronze_policy_files")
on_literal = spark.sql("SELECT regexp_extract(concat('version: 1', chr(10), 'x: 2'), '(?m)^version:[ ]*(.*)$', 1) AS r").first()["r"]
on_column = bronze_t.select(F.max(F.length(F.regexp_extract("content", OLD_PATTERN, 1))).alias("n")).first()["n"]
on_column_no_anchor = bronze_t.select(F.max(F.length(F.regexp_extract("content", OLD_PATTERN[:-1], 1))).alias("n")).first()["n"]
print("old pattern on a SQL literal captures:", repr(on_literal))
print("old pattern on the table column, longest capture:", on_column, "characters")
print("same without the trailing $, longest capture:", on_column_no_anchor, "characters")

def front_matter(field):
    return F.regexp_extract("content", rf"(?m)^{field}:[ \t]*([^\r\n]*)", 1)

by_policy = Window.partitionBy("policy_id").orderBy("version")

silver = (
    spark.table(f"{FQ}.bronze_policy_files")
    .select(
        front_matter("doc_id").alias("doc_id"),
        front_matter("policy_id").alias("policy_id"),
        front_matter("title").alias("title"),
        front_matter("country").alias("country"),
        front_matter("product").alias("product"),
        front_matter("owner").alias("owner"),
        front_matter("version").cast("int").alias("version"),
        F.to_date(front_matter("effective_from")).alias("effective_from"),
        "source_path",
        "content",
    )
    .withColumn("effective_to", F.coalesce(F.lead("effective_from").over(by_policy), F.to_date(F.lit(OPEN_END))))
    .withColumn(
        "status_today",
        F.when(F.col("effective_from") > F.to_date(F.lit(AS_OF)), "upcoming")
        .when(F.col("effective_to") <= F.to_date(F.lit(AS_OF)), "superseded")
        .otherwise("current"),
    )
)
silver.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.silver_policy_docs")
spark.sql(f"COMMENT ON TABLE {FQ}.silver_policy_docs IS 'One row per policy version with its derived validity interval [effective_from, effective_to).'")

display(
    spark.table(f"{FQ}.silver_policy_docs")
    .groupBy("country").pivot("status_today", ["current", "superseded", "upcoming"]).count()
    .orderBy("country")
)
display(
    spark.table(f"{FQ}.silver_policy_docs")
    .where("policy_id IN ('POL-UK-DSP', 'POL-UK-TRF')")
    .select("doc_id", "version", "effective_from", "effective_to", "status_today")
    .orderBy("policy_id", "version")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chunks: split on structure, keep the governance metadata
# MAGIC
# MAGIC Policies are written in numbered sections, and an answer cites a section. So the chunk is the section, prefixed with the document title and the heading so that it still makes sense on its own. Every chunk carries `country` and the validity interval as integers (`yyyymmdd`), which is what the search index filters on.

# COMMAND ----------

# DBTITLE 1,Chunking function and answer checks
def parse_front_matter(md):
    """Split a policy file into its metadata block and its body."""
    meta = {}
    m = re.match(r"^---\n(.*?)\n---\n", md, re.S)
    if not m:
        return meta, md
    for line in m.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, md[m.end():]


def chunk_markdown(md, max_words=220):
    """Structure-aware chunking: one chunk per '## ' section. Every chunk is prefixed with
    the document title and the section heading, so that it still makes sense on its own.
    A section longer than max_words is split on paragraph boundaries.

    Self-contained on purpose (imports inside): it runs as a Spark UDF on the workers.
    """
    import re as _re
    m = _re.match(r"^---\n.*?\n---\n", md, _re.S)
    body = md[m.end():] if m else md
    title, sections = "", []
    for line in body.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append([line[3:].strip(), []])
        elif sections:
            sections[-1][1].append(line)
        elif line.strip():
            sections.append(["Overview", [line]])
    chunks = []
    for index, (heading, lines) in enumerate(sections, 1):
        lead = _re.match(r"^(\d+)\.", heading)
        section_no = int(lead.group(1)) if lead else index
        paragraphs = [p.strip() for p in _re.split(r"\n\s*\n", "\n".join(lines)) if p.strip()]
        parts, current, words = [], [], 0
        for p in paragraphs:
            n = len(p.split())
            if current and words + n > max_words:
                parts.append(current)
                current, words = [], 0
            current.append(p)
            words += n
        if current:
            parts.append(current)
        for part_no, part in enumerate(parts, 1):
            chunks.append({"section_no": section_no, "part_no": part_no, "section_title": heading,
                           "text": "%s > %s\n\n%s" % (title, heading, "\n\n".join(part))})
    return chunks


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text):
    """Every number in a text as a float: '25,000' -> 25000.0 and '1.50' -> 1.5."""
    found = set()
    for m in _NUMBER.finditer(text):
        try:
            found.add(float(m.group(0).rstrip(",").replace(",", "")))
        except ValueError:
            pass
    return found


def contains_value(answer, value):
    """Deterministic check that an answer states an expected value. Numbers are compared
    as numbers, so '£7.5' matches '7.50' while '100' does not match '10'."""
    value = value.strip()
    if _NUMBER.fullmatch(value):
        return float(value.replace(",", "")) in numbers_in(answer)
    return value.lower() in answer.lower()

# COMMAND ----------

# DBTITLE 1,Chunks: one row per section
chunk_type = "array<struct<section_no:int,part_no:int,section_title:string,text:string>>"
chunk_udf = F.udf(
    lambda md: [(c["section_no"], c["part_no"], c["section_title"], c["text"]) for c in chunk_markdown(md)],
    chunk_type,
)

chunks = (
    spark.table(f"{FQ}.silver_policy_docs")
    .withColumn("c", F.explode(chunk_udf("content")))
    .select(
        F.format_string("%s#s%dp%d", "doc_id", "c.section_no", "c.part_no").alias("chunk_id"),
        "doc_id", "policy_id", "title", "country", "product", "version",
        "effective_from", "effective_to",
        F.date_format("effective_from", "yyyyMMdd").cast("int").alias("valid_from"),
        F.date_format("effective_to", "yyyyMMdd").cast("int").alias("valid_to"),
        F.col("c.section_no").alias("section_no"),
        F.col("c.section_title").alias("section_title"),
        F.col("c.text").alias("text"),
        "source_path",
    )
)
chunks.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.policy_chunks")
# The search index syncs from this table incrementally, which needs row-level change data.
spark.sql(f"ALTER TABLE {FQ}.policy_chunks SET TBLPROPERTIES (delta.enableRowTracking = true)")
spark.sql(f"COMMENT ON TABLE {FQ}.policy_chunks IS 'Section-level chunks of every policy version, with country and validity interval. Source table of the search index.'")

print("chunks:", spark.table(f"{FQ}.policy_chunks").count())
display(spark.table(f"{FQ}.policy_chunks").where("doc_id = 'POL-UK-DSP-v2'").select("chunk_id", "country", "valid_from", "valid_to", "text").orderBy("chunk_id"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### A second chunk table: the Purpose sentence folded into every chunk
# MAGIC
# MAGIC Notebook 03 found one weakness in the chosen design: for 15 of 60 questions the answer section is not ranked first, and in 14 of them the section ranked above it is another section of the right document, most often "1. Purpose". The Purpose section repeats the topic words and holds no rule.
# MAGIC
# MAGIC The candidate fix is a chunking change, so it gets its own table and its own index and is measured against the original: the Purpose sentence becomes a line in the header of every other chunk, and the Purpose section is no longer a chunk of its own. No text is lost. `chunk_id` is unchanged, so the same evaluation set scores both.

# COMMAND ----------

# DBTITLE 1,Chunks with the Purpose sentence in the header
spark.sql(f"""
CREATE OR REPLACE TABLE {FQ}.policy_chunks_purpose AS
WITH purpose AS (
  SELECT doc_id, substring(text, instr(text, '\n\n') + 2) AS purpose
  FROM {FQ}.policy_chunks WHERE section_no = 1
)
SELECT c.* EXCEPT (text),
       concat(substring(c.text, 1, instr(c.text, '\n\n') - 1), '\nPurpose: ', p.purpose,
              substring(c.text, instr(c.text, '\n\n'))) AS text
FROM {FQ}.policy_chunks c JOIN purpose p USING (doc_id)
WHERE c.section_no <> 1
""")
spark.sql(f"ALTER TABLE {FQ}.policy_chunks_purpose SET TBLPROPERTIES (delta.enableRowTracking = true)")
spark.sql(f"COMMENT ON TABLE {FQ}.policy_chunks_purpose IS 'Chunking experiment: the Purpose sentence of each policy is folded into the header of every other chunk, and the Purpose section is not a chunk of its own. Same chunk_id as policy_chunks.'")

print("chunks:", spark.table(f"{FQ}.policy_chunks_purpose").count())
print(spark.table(f"{FQ}.policy_chunks_purpose").where("chunk_id = 'POL-UK-DSP-v2#s2p1'").first()["text"][:420])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Evaluation set
# MAGIC
# MAGIC ### Evaluation set: ground truth that is correct by construction
# MAGIC
# MAGIC The expected answers are rendered from the same fact tables as the documents, so they cannot drift from the library. Each question records the agent's country and an as-of date, the document and section that hold the answer, and the values a correct answer has to state.

# COMMAND ----------

# DBTITLE 1,Evaluation questions as data
# (category, policy family, agent country, question key, as-of date or None for "today").
# The agent's country is context, not part of the question text: an agent in Madrid
# does not say "in Spain". That is what makes the country filter matter.
EVAL_SPEC = [
    # direct lookups
    ("direct", "card_disputes", "DE", "provisional", None),
    ("direct", "card_disputes", "DE", "small", None),
    ("direct", "lost_stolen_card", "UK", "liability", None),
    ("direct", "lost_stolen_card", "ES", "liability", None),
    ("direct", "fx_fees", "ES", "rate_day", None),
    ("direct", "intl_transfers", "DE", "cutoff", None),
    ("direct", "intl_transfers", "ES", "limit", None),
    ("direct", "account_closure", "UK", "early_fee", None),
    ("direct", "account_closure", "ES", "dormant", None),
    ("direct", "fraud_claims", "UK", "window", None),
    ("direct", "fraud_claims", "ES", "refund_when", None),
    ("direct", "complaints", "UK", "final", None),
    ("direct", "complaints", "DE", "ombudsman", None),
    ("direct", "kyc_refresh", "DE", "address", None),
    ("direct", "kyc_refresh", "ES", "grace", None),
    ("direct", "bereavement", "UK", "small_estate", None),
    ("direct", "bereavement", "DE", "funeral", None),
    ("direct", "direct_debit_refunds", "UK", "time_limit", None),
    ("direct", "direct_debit_refunds", "DE", "review", None),
    ("direct", "mortgage_erc", "UK", "overpay", None),
    ("direct", "overdraft", "DE", "cap", None),
    ("direct", "goodwill_refunds", "DE", "applied", None),
    # an older version of the same policy gives a different answer
    ("version_trap", "card_disputes", "UK", "window", None),
    ("version_trap", "card_disputes", "ES", "window", None),
    ("version_trap", "fx_fees", "UK", "fx_standard", None),
    ("version_trap", "fx_fees", "DE", "fx_standard", None),
    ("version_trap", "fraud_claims", "DE", "threshold", None),
    ("version_trap", "goodwill_refunds", "UK", "agent_limit", None),
    ("version_trap", "goodwill_refunds", "ES", "agent_limit", None),
    ("version_trap", "atm_limits", "ES", "limit_standard", None),
    ("version_trap", "complaints", "ES", "final", None),
    ("version_trap", "account_closure", "DE", "early_fee", None),
    ("version_trap", "caller_verification", "UK", "fail", None),
    # a version that is already published but not yet in force gives a different answer
    ("upcoming_trap", "intl_transfers", "UK", "fee_online", None),
    ("upcoming_trap", "overdraft", "UK", "ear", None),
    ("upcoming_trap", "lost_stolen_card", "DE", "fee_standard", None),
    # the right document holds several look-alike values (tier, role, risk rating)
    ("tier_trap", "lost_stolen_card", "UK", "fee_plus", None),
    ("tier_trap", "fx_fees", "ES", "fx_plus", None),
    ("tier_trap", "atm_limits", "DE", "limit_premier", None),
    ("tier_trap", "atm_limits", "UK", "limit_standard", None),
    ("tier_trap", "kyc_refresh", "UK", "refresh_standard", None),
    ("tier_trap", "goodwill_refunds", "DE", "leader_limit", None),
    ("tier_trap", "overdraft", "UK", "buffer_plus", None),
    # the question is an identifier, which favours keyword matching
    ("exact_code", "card_disputes", "ES", "form", None),
    ("exact_code", "lost_stolen_card", "ES", "form", None),
    ("exact_code", "atm_limits", "DE", "form", None),
    ("exact_code", "intl_transfers", "DE", "form", None),
    ("exact_code", "fraud_claims", "UK", "form", None),
    ("exact_code", "direct_debit_refunds", "ES", "form", None),
    ("exact_code", "goodwill_refunds", "UK", "code", None),
    # group policies must stay in scope for every country
    ("global_doc", "data_subject_access", "DE", "deadline", None),
    ("global_doc", "data_subject_access", "UK", "form", None),
    ("global_doc", "caller_verification", "ES", "how_many", None),
    ("global_doc", "vulnerable_customers", "UK", "pause", None),
    ("global_doc", "third_party_access", "DE", "poa", None),
    ("global_doc", "third_party_access", "ES", "verbal", None),
    # "what was the rule back then": the superseded version is the right answer
    ("historical", "card_disputes", "UK", "window", "2025-03-01"),
    ("historical", "goodwill_refunds", "UK", "agent_limit", "2024-06-01"),
    ("historical", "fx_fees", "DE", "fx_standard", "2024-01-10"),
    ("historical", "complaints", "ES", "final", "2025-06-01"),
    # the policy exists in other countries but not in the agent's
    ("unanswerable_country", "overdraft", "ES", "ear", None),
    ("unanswerable_country", "overdraft", "ES", "cap", None),
    ("unanswerable_country", "mortgage_erc", "ES", "overpay", None),
    ("unanswerable_country", "mortgage_erc", "ES", "statement", None),
]

# Topics with no policy at all. Several sit close to real content on purpose.
UNANSWERABLE_TOPICS = [
    ("UK", "Can a customer use their debit card to buy cryptocurrency, and is there a fee for it?"),
    ("DE", "What are the dealing fees on our share trading account?"),
    ("ES", "What is the annual rental charge for a safe deposit box?"),
    ("UK", "What interest rate do we offer on a small business loan?"),
    ("DE", "How do I process a travel insurance claim for a Premier customer?"),
]

NOT_COVERED = ("Not covered by the policy library available for this country. The assistant should say "
               "that it cannot find a policy for this and point the agent to a team leader.")


def build_eval_set():
    rows = []
    for category, topic, country, qkey, as_of in EVAL_SPEC:
        t = TOPICS[topic]
        q = t["questions"][qkey]
        as_of = as_of or AS_OF
        doc_country = "GLOBAL" if t["countries"] == ["GLOBAL"] else country
        row = {"category": category, "country": country, "as_of": as_of, "question": q["q"],
               "answerable": False, "expected_doc_id": None, "expected_policy_id": None,
               "expected_chunk_id": None, "expected_answer": NOT_COVERED, "key_values": []}
        if doc_country in t["countries"]:
            version = version_valid_on(topic, doc_country, as_of)
            facts = facts_of(topic, doc_country, version)
            keys = q.get("keys", [])
            if isinstance(keys, dict):
                keys = keys[doc_country]
            pid = policy_id_of(topic, doc_country)
            doc_id = "%s-v%d" % (pid, version)
            row.update({
                "answerable": True, "expected_doc_id": doc_id, "expected_policy_id": pid,
                "expected_chunk_id": "%s#s%dp1" % (doc_id, SECTION_NO[q.get("section", "rules")]),
                "expected_answer": fill(q["a"], facts),
                "key_values": [facts.get(k, k) for k in keys],   # a key that is not a fact is a literal
            })
        rows.append(row)
    for country, question in UNANSWERABLE_TOPICS:
        rows.append({"category": "unanswerable_topic", "country": country, "as_of": AS_OF, "question": question,
                     "answerable": False, "expected_doc_id": None, "expected_policy_id": None,
                     "expected_chunk_id": None, "expected_answer": NOT_COVERED, "key_values": []})
    for i, row in enumerate(rows, 1):
        row["question_id"] = "Q%03d" % i
    return rows

# COMMAND ----------

# DBTITLE 1,Write the evaluation set
EVAL = build_eval_set()

eval_columns = ["question_id", "category", "country", "as_of", "question", "answerable",
                "expected_doc_id", "expected_policy_id", "expected_chunk_id", "expected_answer", "key_values"]
eval_schema = ("question_id string, category string, country string, as_of string, question string, answerable boolean, "
               "expected_doc_id string, expected_policy_id string, expected_chunk_id string, expected_answer string, "
               "key_values array<string>")

(spark.createDataFrame([tuple(r[c] for c in eval_columns) for r in EVAL], schema=eval_schema)
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.eval_questions"))
spark.sql(f"COMMENT ON TABLE {FQ}.eval_questions IS 'Evaluation questions with the agent context (country, as-of date) and ground truth derived from the policy fact tables.'")

display(spark.table(f"{FQ}.eval_questions").groupBy("category", "answerable").count().orderBy("category"))
display(spark.table(f"{FQ}.eval_questions").where("question_id IN ('Q023', 'Q034', 'Q057', 'Q061')"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Checks
# MAGIC
# MAGIC ### Checks
# MAGIC
# MAGIC The pipeline derived the validity intervals with a window function. The generator knows which version is really in force. The two must agree before anything is indexed.

# COMMAND ----------

# DBTITLE 1,Validate the pipeline against the generator
docs_t = spark.table(f"{FQ}.silver_policy_docs")
chunks_t = spark.table(f"{FQ}.policy_chunks")
purpose_t = spark.table(f"{FQ}.policy_chunks_purpose")
eval_t = spark.table(f"{FQ}.eval_questions")

as_of_date = f"DATE'{AS_OF}'"
in_force = {r["policy_id"]: r["doc_id"] for r in
            docs_t.where(f"effective_from <= {as_of_date} AND effective_to > {as_of_date}").select("policy_id", "doc_id").collect()}
expected_in_force = {policy_id_of(t, c): "%s-v%d" % (policy_id_of(t, c), version_valid_on(t, c))
                     for t, spec in TOPICS.items() for c in spec["countries"]}

n_docs, n_chunks = docs_t.count(), chunks_t.count()
bad_front_matter = docs_t.where(
    "doc_id NOT RLIKE '^POL-[A-Z]+-[A-Z]+-v[0-9]+$' OR country NOT IN ('UK', 'DE', 'ES', 'GLOBAL') "
    "OR version IS NULL OR effective_from IS NULL OR length(title) > 80"
).count()
missing_expected_chunks = (eval_t.where("answerable").join(chunks_t, eval_t.expected_chunk_id == chunks_t.chunk_id, "left_anti").count())
n_purpose = purpose_t.count()
missing_in_purpose = (eval_t.where("answerable").join(purpose_t, eval_t.expected_chunk_id == purpose_t.chunk_id, "left_anti").count())
purpose_not_folded = purpose_t.where("instr(text, 'Purpose: ') = 0").count()
overlaps = spark.sql(f"""
    SELECT count(*) AS n FROM {FQ}.silver_policy_docs a JOIN {FQ}.silver_policy_docs b
      ON a.policy_id = b.policy_id AND a.version < b.version AND a.effective_to > b.effective_from
""").first()["n"]

checks = [
    ("every generated file reached silver", n_docs == len(DOCS), f"{n_docs} of {len(DOCS)}"),
    ("doc_id is unique", docs_t.select("doc_id").distinct().count() == n_docs, f"{n_docs} rows"),
    ("front matter parsed into single-line values", bad_front_matter == 0, f"{bad_front_matter} bad rows"),
    ("six sections per document", n_chunks == n_docs * 6, f"{n_chunks} chunks"),
    ("chunk_id is unique", chunks_t.select("chunk_id").distinct().count() == n_chunks, f"{n_chunks} rows"),
    ("validity intervals of a policy never overlap", overlaps == 0, f"{overlaps} overlaps"),
    ("derived version in force matches the generator", in_force == expected_in_force, f"{len(in_force)} policies in force on {AS_OF}"),
    ("every answerable question points at an existing chunk", missing_expected_chunks == 0, f"{missing_expected_chunks} missing"),
    ("purpose table: five chunks per document, each with the Purpose line", n_purpose == n_docs * 5 and purpose_not_folded == 0, f"{n_purpose} chunks, {purpose_not_folded} without the line"),
    ("purpose table: every answerable question still has its chunk", missing_in_purpose == 0, f"{missing_in_purpose} missing"),
]
display(spark.createDataFrame(checks, "check string, passed boolean, detail string"))

failed = [name for name, ok, _ in checks if not ok]
assert not failed, f"Checks failed: {failed}"
print("All checks passed")
