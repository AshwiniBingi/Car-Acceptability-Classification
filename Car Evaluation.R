# ---------------------------
# 0. Setup - libraries & path
# ---------------------------
required_pkgs <- c("caret","e1071","randomForest","rpart","rpart.plot",
                   "klaR","class","pROC","ggplot2","dplyr","tibble","caretEnsemble","ROCR")
installed <- required_pkgs %in% rownames(installed.packages())
if(any(!installed)){
  install.packages(required_pkgs[!installed], dependencies=TRUE)
}

library(caret)
library(e1071)         # svm, etc.
library(randomForest)
library(rpart)
library(rpart.plot)
library(klaR)          # Naive Bayes (nb)
library(class)         # knn
library(pROC)
library(ggplot2)
library(dplyr)
library(tibble)
library(caretEnsemble)
library(ROCR)
library(scales)




# Set your data directory here (change if different)
data_dir <- "D:/car+evaluation"        # <-- CHANGE this if your path is different

# Input file (the official UCI file is car.data or car.csv)
data_file <- file.path(data_dir, "car.data")  # or "car.csv"


# ---------------------------
# 1. Load the dataset
# ---------------------------
# The car.data file is comma-separated, no header in original
car <- read.csv(data_file, header = FALSE, stringsAsFactors = FALSE)

# Assign column names according to UCI description
colnames(car) <- c("buying","maint","doors","persons","lug_boot","safety","class")

# Quick peek
cat("Dataset dims:", dim(car), "\n")
str(car)
head(car)


# ---------------------------
# 2. Basic preprocessing
# ---------------------------
# Convert all to factors (categorical as in UCI)
car[] <- lapply(car, function(x) {
  if(is.character(x)) x <- as.factor(x)
  else x
})

# Confirm
str(car)


# ---------------------------
# 3. Exploratory summary (for report)
# ---------------------------
summary_table <- as.data.frame(lapply(car, function(x) {
  if(is.factor(x)) {
    paste0(levels(x), collapse = ", ")
  } else NA
}))

# Class distribution
class_counts <- table(car$class)
cat("Class distribution:\n")
print(class_counts)

# ensure factor levels are readable
car <- car %>% mutate(
  buying = factor(buying, levels = c("vhigh","high","med","low")),
  maint  = factor(maint,  levels = c("vhigh","high","med","low")),
  doors  = factor(doors,  levels = c("2","3","4","5more")),
  persons= factor(persons,levels = c("2","4","more")),
  lug_boot = factor(lug_boot, levels = c("small","med","big")),
  safety = factor(safety, levels = c("low","med","high")),
  class  = factor(class, levels = c("unacc","acc","good","vgood"))
)


# 1) Class distribution (count)
p1 <- ggplot(car, aes(x = class, fill = class)) +
  geom_bar() +
  geom_text(stat='count', aes(label=..count..), vjust=-0.4, size=4) +
  labs(title = "Class distribution", x = "Car acceptability (class)", y = "Count") +
  theme_minimal() + theme(legend.position = "none")

print(p1)

# 2) Persons capacity vs Class (stacked proportion bar)
p2 <- ggplot(car, aes(x = persons, fill = class)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = percent_format()) +
  labs(title = "Proportion of class by persons capacity",
       x = "Persons capacity", y = "Proportion (stacked)") +
  theme_minimal() +
  scale_fill_brewer(palette = "Set2", name = "Class")

print(p2)

# 3) Stacked bar: Class by Buying (count, dodged for clarity)
p3 <- ggplot(car, aes(x = buying, fill = class)) +
  geom_bar(position = "dodge") +
  labs(title = "Class counts by Buying price (dodged)", x = "Buying", y = "Count") +
  theme_minimal() +
  scale_fill_brewer(palette = "Set2", name = "Class")

print(p3)

# 4) Heatmap (tile) of contingency: lug_boot vs class
ct <- car %>%
  group_by(lug_boot, class) %>%
  summarise(n = n(), .groups = "drop") %>%
  group_by(lug_boot) %>%
  mutate(pct = n / sum(n))

p4 <- ggplot(ct, aes(x = lug_boot, y = class, fill = pct)) +
  geom_tile(color = "white") +
  geom_text(aes(label = scales::percent(pct, accuracy = 0.1)), size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue", labels = percent) +
  labs(title = "Proportion heatmap: class vs lug_boot", x = "Luggage boot size", y = "Class", fill = "Proportion") +
  theme_minimal()

print(p4)

# 5) Scatter-style jitter plot: safety vs buying, colored by class
p_scatter1 <- ggplot(car, aes(x = buying, y = safety, color = class)) +
  geom_jitter(width = 0.2, height = 0.2, alpha = 0.7, size = 2) +
  labs(title = "Jitter Scatter Plot: Safety vs Buying",
       x = "Buying Price",
       y = "Safety Rating",
       color = "Class") +
  theme_minimal()

print(p_scatter1)

# ---------------------------
# 4. Train/test split (stratified)
# ---------------------------
set.seed(123)   # reproducibility
train_index <- createDataPartition(car$class, p = 0.75, list = FALSE)
train_data <- car[train_index, ]
test_data  <- car[-train_index, ]

cat("Train/test sizes:", nrow(train_data), nrow(test_data), "\n")


# ---------------------------
# 5. Modeling using caret 
# ---------------------------
# Ensure numeric (dummy) datasets exist for SVM & KNN
if(!exists("train_num") || !exists("test_num")) {
  dummies <- dummyVars(class ~ ., data = train_data)
  train_num <- as.data.frame(predict(dummies, newdata = train_data))
  test_num  <- as.data.frame(predict(dummies, newdata = test_data))
  train_num$class <- train_data$class
  test_num$class  <- test_data$class
}

# trainControl with no resampling / no tuning
ctrl_none <- trainControl(method = "none", classProbs = TRUE)

set.seed(123)

# 5.1 Decision Tree (rpart) - fixed cp (renamed to model_dt)
model_dt <- train(class ~ ., data = train_data,
                  method = "rpart",
                  trControl = ctrl_none,
                  tuneGrid = data.frame(cp = 0.01))

# 5.2 Random Forest - fixed mtry (sqrt rule)
m_try <- floor(sqrt(ncol(train_data) - 1))
model_rf <- train(class ~ ., data = train_data,
                  method = "rf",
                  trControl = ctrl_none,
                  tuneGrid = data.frame(mtry = m_try),
                  ntree = 500)

# 5.3 K-Nearest Neighbours (k = 5) - uses numeric dummy data
model_knn <- train(class ~ ., data = train_num,
                   method = "knn",
                   preProcess = c("center", "scale"),
                   trControl = ctrl_none,
                   tuneGrid = data.frame(k = 5))
# ---------------------------
# Predictions & Evaluation (printed only)
# ---------------------------
compute_macro_metrics <- function(cm) {
  byClass <- as.data.frame(cm$byClass)
  precision <- mean(byClass$Precision, na.rm = TRUE)
  recall    <- mean(byClass$Recall, na.rm = TRUE)
  f1        <- mean(byClass$F1, na.rm = TRUE)
  accuracy  <- as.numeric(cm$overall["Accuracy"])
  list(accuracy = accuracy, precision_macro = precision, recall_macro = recall, f1_macro = f1)
}

# Decision Tree
pred_dt <- predict(model_dt, newdata = test_data)
cm_dt <- confusionMatrix(pred_dt, test_data$class)
cat("\n--- Decision Tree (rpart) ---\n")
print(cm_dt)
print(compute_macro_metrics(cm_dt))

# Random Forest
pred_rf <- predict(model_rf, newdata = test_data)
cm_rf <- confusionMatrix(pred_rf, test_data$class)
cat("\n--- Random Forest ---\n")
print(cm_rf)
print(compute_macro_metrics(cm_rf))

# KNN
pred_knn <- predict(model_knn, newdata = test_num)
cm_knn <- confusionMatrix(pred_knn, test_num$class)
cat("\n--- KNN (k=5) ---\n")
print(cm_knn)
print(compute_macro_metrics(cm_knn))

# Summarize accuracies for quick comparison
acc_table <- data.frame(
  Model = c("DecisionTree", "RandomForest", "KNN"),
  Accuracy = c(compute_macro_metrics(cm_dt)$accuracy,
               compute_macro_metrics(cm_rf)$accuracy,
               compute_macro_metrics(cm_knn)$accuracy)
)
cat("\nModel accuracy summary:\n")
print(acc_table)


# ---------------------------
# 6. Accuracy Comparison Bar Plot
# ---------------------------
# Convert Model column to factor for plotting
acc_table$Model <- factor(acc_table$Model, levels = acc_table$Model)

# Create bar plot
ggplot(acc_table, aes(x = Model, y = Accuracy, fill = Model)) +
  geom_bar(stat = "identity", width = 0.6) +
  geom_text(aes(label = round(Accuracy, 3)), 
            vjust = -0.5, size = 5) +
  labs(title = "Accuracy Comparison of Classification Models",
       x = "Model",
       y = "Accuracy Score") +
  theme_minimal(base_size = 14) +
  theme(legend.position = "none")


# ---------------------------
# 7. ROC curves (one-vs-rest) for each model and AUC table
# ---------------------------

library(pROC)
library(ggplot2)
library(tidyr)

# ensure output directory exists
output_dir <- file.path(data_dir, "results_R")
if(!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

# list of models and the test data to use for each
models_info <- list(
  DecisionTree = list(model = model_dt, test = test_data),
  RandomForest = list(model = model_rf, test = test_data),
  KNN = list(model = model_knn, test = test_num)  # KNN uses numeric dummy test
)

# helper: compute per-class ROC objects and AUCs for a single model
compute_model_roc <- function(model_obj, test_df, true_labels) {
  # try to get predicted probabilities
  probs <- tryCatch({
    predict(model_obj, newdata = test_df, type = "prob")
  }, error = function(e) {
    NULL
  })
  if(is.null(probs)) {
    message("Model '", deparse(substitute(model_obj)), "' does not provide probability predictions. Skipping ROC for this model.")
    return(NULL)
  }
  classes <- colnames(probs)
  rocs <- list()
  aucs <- numeric(length(classes))
  names(aucs) <- classes
  for(i in seq_along(classes)) {
    cl <- classes[i]
    # response must be logical/factor for roc(): TRUE for positives
    resp <- as.integer(true_labels == cl)
    roc_obj <- tryCatch({
      roc(response = resp, predictor = probs[[cl]], quiet = TRUE)
    }, error = function(e) NULL)
    if(!is.null(roc_obj)) {
      rocs[[cl]] <- roc_obj
      aucs[cl] <- as.numeric(auc(roc_obj))
    } else {
      rocs[[cl]] <- NULL
      aucs[cl] <- NA
    }
  }
  list(rocs = rocs, aucs = aucs, probs = probs)
}

# loop over models, compute ROCs, plot and save
for(model_name in names(models_info)) {
  info <- models_info[[model_name]]
  model_obj <- info$model
  test_df <- info$test
  # determine true labels (from appropriate test set)
  if("class" %in% names(test_df)) {
    true_labels <- test_df$class
  } else if(exists("test_data") && "class" %in% names(test_data) && identical(test_df, test_num)) {
    # for numeric test (test_num) use original test_data labels
    true_labels <- test_data$class
  } else {
    stop("Cannot determine true labels for model: ", model_name)
  }
  
  res <- compute_model_roc(model_obj, test_df, true_labels)
  if(is.null(res)) {
    message("Skipping ROC plot for ", model_name, " (no probabilities).")
    next
  }
  
  # assemble ROC objects into a dataframe for ggplot
  roc_list <- res$rocs
  aucs <- res$aucs
  
  # prepare data frame: for each class extract sensitivities/specificities (as TPR/FPR)
  roc_dfs <- lapply(names(roc_list), function(cl) {
    roc_obj <- roc_list[[cl]]
    if(is.null(roc_obj)) return(NULL)
    df <- data.frame(
      fpr = 1 - roc_obj$specificities,
      tpr = roc_obj$sensitivities,
      class = cl,
      stringsAsFactors = FALSE
    )
    # ensure ordering for plotting
    df[order(df$fpr, df$tpr), ]
  })
  roc_dfs <- Filter(Negate(is.null), roc_dfs)
  if(length(roc_dfs) == 0) {
    message("No valid ROC objects for ", model_name, ", skipping.")
    next
  }
  roc_df_all <- bind_rows(roc_dfs)
  
  # create ggplot ROC
  colors <- scales::hue_pal()(length(unique(roc_df_all$class)))
  p <- ggplot(roc_df_all, aes(x = fpr, y = tpr, color = class)) +
    geom_line(size = 1) +
    geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey50") +
    labs(title = paste0("ROC curves (one-vs-rest) - ", model_name),
         x = "False Positive Rate (1 - Specificity)",
         y = "True Positive Rate (Sensitivity)",
         color = "Class") +
    theme_minimal(base_size = 13) +
    scale_color_manual(values = colors) +
    coord_equal()
  
  # add AUC labels in the legend by modifying labels
  auc_labels <- paste0(names(aucs), " (AUC=", sprintf("%.3f", aucs), ")")
  names(auc_labels) <- names(aucs)
  p <- p + scale_color_manual(values = colors, labels = auc_labels)
  
  print(p)
  
  # save PNG
  #file_png <- file.path(output_dir, paste0("ROC_one_vs_rest_", model_name, ".png"))
  #ggsave(filename = file_png, plot = p, width = 7, height = 6, dpi = 300)
  #message("Saved ROC plot for ", model_name, " to: ", file_png)
  
  # print AUC table for this model
  auc_table <- data.frame(Model = model_name, Class = names(aucs), AUC = as.numeric(aucs), row.names = NULL)
  print(auc_table)
}
