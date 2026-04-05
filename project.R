# Install necessary packages if you haven't already:
# install.packages(c("tidyverse", "tm", "e1071", "gridExtra"))

library(tidyverse)
library(tm)
library(e1071)
library(gridExtra)

# 1. Load the dataset
df <- read.csv("dataset.csv")

# 2. Text Preprocessing & TF-IDF Extraction
corpus <- Corpus(VectorSource(df$text_content))
corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, removePunctuation)
corpus <- tm_map(corpus, removeWords, stopwords("en"))

# Convert to Document-Term Matrix
dtm <- DocumentTermMatrix(corpus, control = list(weighting = weightTfIdf))
X <- as.data.frame(as.matrix(dtm))
X$is_manipulative <- as.factor(df$is_manipulative)

# 3. Train the Model (Using Naive Bayes for text classification)
model <- naiveBayes(is_manipulative ~ ., data = X)

# 4. Get Predictions, Probabilities & Accuracy
predictions <- predict(model, X)
pred_prob <- predict(model, X, type = "raw")[,2] # Probability for class '1'

df$prediction <- as.numeric(as.character(predictions))
df$pred_prob <- pred_prob

accuracy <- sum(df$prediction == df$is_manipulative) / nrow(df)
cat("Accuracy Value:", round(accuracy * 100, 2), "%\n\n")

# Print the prediction table
print(df[, c("post_id", "is_manipulative", "prediction", "pred_prob")])

# 5. Graphical Report (Line and Scatter)
df$text_length <- nchar(as.character(df$text_content))

# Scatter Plot: Text Length vs Predicted Probability
p1 <- ggplot(df, aes(x = text_length, y = pred_prob, color = as.factor(is_manipulative))) +
  geom_point(size = 4, alpha = 0.8) +
  labs(title = "Scatter: Length vs Predicted Prob",
       x = "Text Length (Characters)",
       y = "Predicted Probability (Manipulative)",
       color = "Actual Class") +
  theme_minimal()

# Line Plot: Predicted Probabilities over Post ID
p2 <- ggplot(df, aes(x = factor(post_id), group = 1)) +
  geom_line(aes(y = pred_prob, color = "Predicted Prob"), linewidth = 1) +
  geom_point(aes(y = pred_prob, color = "Predicted Prob"), size = 2) +
  geom_point(aes(y = is_manipulative, color = "Actual Class"), size = 3) +
  scale_color_manual(values = c("Predicted Prob" = "blue", "Actual Class" = "red")) +
  labs(title = "Line: Predictions over Post ID",
       x = "Post ID",
       y = "Value",
       color = "Legend") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# Show both plots side-by-side
grid.arrange(p1, p2, ncol = 2)