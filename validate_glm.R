# Independent R Validation of Binomial GLM Flight Claim Frequency Model

set.seed(42)

# 1. Load & prepare data (matching train_model.py preprocessing)
cols <- c("MONTH", "DAY_OF_WEEK", "AIRLINE", "SCHEDULED_DEPARTURE",
          "ARRIVAL_DELAY", "CANCELLED", "DISTANCE")
df <- read.csv("flights.csv", stringsAsFactors = FALSE)[, cols]
df <- na.omit(df[df$CANCELLED == 1 | !is.na(df$ARRIVAL_DELAY), ])

df$CLAIM <- ifelse(df$CANCELLED == 1 | df$ARRIVAL_DELAY >= 120, 1, 0)
df$DEP_HOUR <- floor(df$SCHEDULED_DEPARTURE / 100)

# Stratified sample (150k rows for fast Base R execution)
idx_1 <- sample(which(df$CLAIM == 1), min(15000, sum(df$CLAIM == 1)))
idx_0 <- sample(which(df$CLAIM == 0), 135000)
sub_df <- df[c(idx_1, idx_0), ]

# 2. Fit Binomial GLM (Logit link)
fit_r <- glm(
  CLAIM ~ factor(MONTH) + factor(DAY_OF_WEEK) + factor(AIRLINE) +
    DEP_HOUR + I(DEP_HOUR^2) + DISTANCE,
  data = sub_df,
  family = binomial(link = "logit")
)

# 3. Output key coefficients & dispersion diagnostic
cat("\n=== R Binomial GLM Key Coefficients ===\n")
coef_table <- summary(fit_r)$coefficients
print(round(coef_table[c("(Intercept)", "DEP_HOUR", "I(DEP_HOUR^2)", "DISTANCE"), ], 6))

dispersion <- deviance(fit_r) / df.residual(fit_r)
cat(sprintf("\nAIC: %.1f | Dispersion (Deviance/df): %.4f\n", AIC(fit_r), dispersion))
