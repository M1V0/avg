library(tidyverse)
library(geomorph)
library(emmeans)
library(mgcv)

landmarks_d <- read_csv("face_landmarks_diffusion.csv") |> mutate(source = "diffusion")
landmarks_s <- read_csv("face_landmarks_GAN.csv") |> mutate(source = "gan")
landmarks_r <- read_csv("face_landmarks_real.csv")  |> mutate(source = "real")


#landmarks_d |> na.omit() |> nrow()
#landmarks_s |> na.omit() |> nrow()
#landmarks_r |> na.omit() |> nrow()


accuracy <- read_csv("/Users/ivorym/Documents/Research/PoP/Other/LM_accuracy/exp1_acc_summary.csv")

luminance <- bind_rows(
  read_csv("luminance_face_mesh_FireFly.csv") |> select(-source),
  read_csv("luminance_face_mesh_StyleGAN2.csv") |> select(-source),
  read_csv("luminance_face_mesh_FFHQ.csv") |> select(-source)
) |> 
  mutate(image_name = str_remove(image_name, "\\.png")) |> 
  mutate(image_name = str_remove(image_name, "\\.match")) 

edge_gradient <- bind_rows(
  read_csv("sobel_face_mesh_FireFly.csv") |> select(-source),
  read_csv("sobel_face_mesh_StyleGAN2.csv") |> select(-source),
  read_csv("sobel_face_mesh_FFHQ.csv") |> select(-source)
) |> 
  mutate(image_name = str_remove(image_name, "\\.png")) |> 
  mutate(image_name = str_remove(image_name, "\\.match")) 

realism <- read_csv("exp1_acc_raw_data 1.csv") |> 
  pivot_longer(cols = -Participant_number, names_to = "image") |> na.omit()  |> 
  mutate(type = case_when(str_detect(image, "\\.R\\.") ~ "real", .default = "synthetic")) |> 
  mutate(realism = case_when(type == "synthetic" & value == 1 ~ 0,
                             type == "synthetic" & value == 0 ~ 1,
                             type == "real" & value == 1 ~ 1,
                             type == "real" & value == 0 ~ 0)) |>  # reported as "real"
  group_by(image) |> 
  summarise(realism = mean(realism)) 

trust_ratings <- read_csv("exp2_trust_raw_data.csv") |> 
  pivot_longer(cols = -Participant_number, names_to = "image") |> na.omit() |> 
  group_by(image) |> 
  summarise(trustworthiness = mean(value)) #between 4 and 8 ratings for each image

raw_landmarks <- bind_rows(landmarks_d, landmarks_s, landmarks_r)

raw_landmarks$source <- factor(raw_landmarks$source, levels = c("real", "gan", "diffusion"))


# calculate procrustean averageness

numeric_data <- raw_landmarks |> select(-image, -source)

reshape_landmarks <- function(df_row) {
  matrix(
    as.numeric(df_row),
    ncol = 3,
    byrow = TRUE
  )
}

coords <- lapply(
  1:nrow(numeric_data),
  function(i) reshape_landmarks(numeric_data[i, ])
)

coords_array <- simplify2array(coords)

gpa <- gpagen(coords_array, print.progress = FALSE)

real_idx <- which(raw_landmarks$source == "real")

mean_real_shape <- apply(
  gpa$coords[,, real_idx],
  c(1, 2),
  mean
)

#write_csv(as.data.frame(mean_real_shape), "mean_real_shape.csv")



averageness <- apply(gpa$coords, 3, function(face) {
  sqrt(sum((face - mean_real_shape)^2))
})


# calculate face yaw

left_eye  <- as.matrix(raw_landmarks[, c("lm_33_x", "lm_33_y", "lm_33_z")])
right_eye <- as.matrix(raw_landmarks[, c("lm_263_x", "lm_263_y", "lm_263_z")])
iod <- sqrt(rowSums((left_eye - right_eye)^2))

z_left  <- raw_landmarks$lm_234_z #left cheek
z_right <- raw_landmarks$lm_454_z #right cheek

yaw_proxy <- (z_left - z_right) / iod


# combine data

landmarks <- raw_landmarks |> 
  mutate(averageness = -averageness) |> 
  mutate(yaw = atan(yaw_proxy) * 180 / pi) |> 
  select(image, source, averageness, yaw) |> 
  mutate(image = str_remove(image, "\\.png")) |> 
  mutate(image = str_remove(image, "\\.match")) |> 
  mutate(gender = case_when(str_detect(image, "\\.F$") ~ "female",
                            str_detect(image, "\\.M$") ~ "male"),
         ethnicity = case_when(str_detect(image, "\\.B\\.") ~ "black",
                               str_detect(image, "\\.EA\\.") ~ "eastAsian",
                               str_detect(image, "\\.SA\\.") ~ "southAsian",
                               str_detect(image, "\\.W\\.") ~ "white")
         ) |> 
  left_join(accuracy, by = join_by(image)) |> 
  left_join(trust_ratings, by = join_by(image)) |> 
  left_join(realism, by = join_by(image)) |> 
  mutate(averageness_s = as.numeric(scale(averageness))) |> 
  left_join(luminance, by = c("image" = "image_name")) |> 
  left_join(edge_gradient, by = c("image" = "image_name"))

# explore ----

# ----
#pca <- gm.prcomp(gpa$coords)
#write_rds(pca, "pca.RDS")
pca <- readRDS("pca.RDS")


real_centroid_pc <- colMeans(pca$x[real_idx, ])

gan_idx <- which(raw_landmarks$source == "gan")
diff_idx <- which(raw_landmarks$source == "diffusion")

gan_centroid_pc <- colMeans(pca$x[gan_idx, ])
diff_centroid_pc <- colMeans(pca$x[diff_idx, ])


pca_df <- as.data.frame(pca$x) |> mutate(source = landmarks$source)

hulls <- pca_df |>
  group_by(source) |>
  slice(chull(Comp1, Comp2)) |> rename("Face Source" = source) |> 
  mutate(`Face Source` = case_when(`Face Source` == "real" ~ "Real",
                                   `Face Source` == "gan" ~ "GAN",
                                   `Face Source` == "diffusion" ~ "Diffusion",
                                   ))

plot(pca)

pca_df_plot <- pca_df |> rename("Face Source" = source) |> 
  mutate(`Face Source` = case_when(`Face Source` == "real" ~ "Real",
                                   `Face Source` == "gan" ~ "GAN",
                                   `Face Source` == "diffusion" ~ "Diffusion",
  ))

pca_df_plot$`Face Source` <- factor(
  pca_df_plot$`Face Source`,
  levels = c("Real", "GAN", "Diffusion")
)

png("images/PCA.png")

ggplot(pca_df_plot, aes(x = Comp1, y = Comp2, colour = `Face Source`, shape = `Face Source`)) +
  geom_hline(yintercept = 0) +
  geom_vline(xintercept = 0) +
  geom_point() +
  stat_ellipse(
    aes(
      group = forcats::fct_rev(`Face Source`),  # controls draw order only
      fill  = `Face Source`
    ),
    geom = "polygon",
    type = "norm",
    level = 0.95,
    alpha = 0.2,
    colour = NA
  ) +
  #geom_polygon(data = hulls,
  #             aes(fill = `Face Source`),
  #             alpha = 0.2,
  #             colour = NA) +
  annotate("point", x = real_centroid_pc[1],
           y = real_centroid_pc[2],
           size = 5, colour = "red") + 
  annotate("point", x = gan_centroid_pc[1],
           y = gan_centroid_pc[2],
           size = 5, colour = "darkgreen", shape = "triangle") + 
  annotate("point", x = diff_centroid_pc[1],
           y = diff_centroid_pc[2],
           size = 5,  colour = "blue", shape = "square") + 
  labs(x = "Dimension 1 (39.43% variance)", y = "Dimension 2 (12.35% variance)") +
  theme_bw() +
  theme(legend.position = "bottom",
        text = element_text(size = 18))
  
dev.off()
# ----

avg_vals <- c(-1, 0, 1)  # -1SD, mean, +1SD


landmarks |> 
  group_by(source) |> 
  summarise(mean = mean(averageness),
            SD = sd(averageness))


## yaw ----
landmarks |> group_by(source) |> 
  summarise(mean(yaw),
            sd(yaw))

landmarks |> 
  ggplot(aes(source, yaw)) +
  geom_boxplot()

# does the face angle to camera change averageness? No
ggplot(landmarks, aes(averageness, yaw)) +
  geom_point() + 
  geom_smooth(method = "lm")

#or accuracy? No
ggplot(landmarks, aes(accuracy, yaw)) +
  geom_point() + 
  geom_smooth(method = "lm")

lm(averageness ~ yaw, landmarks) |> summary()
lm(trustworthiness ~ yaw, landmarks) |> summary()
lm(realism ~ yaw, landmarks) |> summary()
lm(accuracy ~ yaw, landmarks) |> summary()

## luminance ----
landmarks |> 
  ggplot(aes(source, mean_lum_full)) +
           geom_boxplot()

landmarks |> 
  ggplot(aes(source, mean_lum_face)) +
  geom_boxplot()

lm(mean_lum_full ~ source, data = landmarks) |> summary()
emmeans(lm(mean_lum_full ~ source, data = landmarks), pairwise ~ source)
lm(mean_lum_face ~ source, data = landmarks) |> summary()
emmeans(lm(mean_lum_face ~ source, data = landmarks), pairwise ~ source)
# face luminance is not significantly different between the three sources, BUT full image luminance is. 
# GAN is lower in luminance compared to both real and diffusion faces. For like 2% variance though.

## ---- gradients
landmarks |> 
  ggplot(aes(source, mean_grad_mag_full)) +
  geom_boxplot()

landmarks |> 
  ggplot(aes(source, mean_grad_mag_face)) +
  geom_boxplot()

lm(averageness ~ mean_grad_mag_full + mean_grad_mag_face, landmarks) |> summary()
lm(trustworthiness ~ mean_grad_mag_full + mean_grad_mag_face, landmarks) |> summary()
lm(realism ~ mean_grad_mag_full + mean_grad_mag_face, landmarks) |> summary()
lm(accuracy ~ mean_grad_mag_full + mean_grad_mag_face, landmarks) |> summary()

## ----

landmarks |> 
  group_by(source, gender, ethnicity) |> 
  summarise(mean = mean(averageness),
            sd = sd(averageness))


landmarks |> 
  ggplot(aes(source, averageness, fill = ethnicity)) +
  geom_boxplot()



## Accuracy ----
png("images/accuracy_avg.png")
landmarks |> 
  mutate(source = case_when(source == "real" ~ "Real",
                                   source == "gan" ~ "GAN",
                            source == "diffusion" ~ "Diffusion",
  )) |> 
  ggplot(aes(averageness_s,accuracy, colour = source)) +
  geom_vline(xintercept = -1, lty = 2, alpha = .5) +
  geom_vline(xintercept =  0, lty = 2, alpha = .5) +
  geom_vline(xintercept =  1, lty = 2, alpha = .5) +
  geom_point(alpha = .35) +
  geom_smooth(method = "lm", se = FALSE) +
  theme_bw() +
  theme(legend.position = "bottom", text = element_text(size = 18)) +
  lims(x = c(-3, 2.5)) +
  labs(x = "Averageness", y = "Accuracy", colour = "Face Source")
dev.off()

mod_acc <-   gam(accuracy ~ averageness_s*source, data = landmarks)
mod_acc_lm <- lm(accuracy ~ averageness_s*source, data = landmarks)

summary(mod_acc)$r.sq
summary(mod_acc_lm)$r.sq

AIC(mod_acc)
AIC(mod_acc_lm)

anova(mod_acc, mod_acc_lm)

gam(accuracy ~ source + s(averageness_s, by = source), data = landmarks) |> 
  summary()

summary(gam(accuracy ~ averageness_s*source, data = landmarks))$r.sq

mod_acc_lm |> summary()

performance::check_model(mod_acc_lm)

emtrends(mod_acc_lm, pairwise ~ source, var = "averageness_s")

cor.test(landmarks[landmarks$source == "gan",]$averageness_s, landmarks[landmarks$source == "gan",]$accuracy)

test(emtrends(mod_acc_lm, ~ source, var = "averageness_s"))

emmeans(mod_acc_lm, pairwise ~ source | averageness_s, at = list(averageness_s = avg_vals))


emmeans(mod_acc_lm, ~ source | averageness_s, at = list(averageness_s = avg_vals))


# trust ----
mod_trust <- gam(trustworthiness ~ 
                   averageness_s*source*gender +
                   averageness_s*source*ethnicity+ 
                   yaw + mean_lum_full, data = landmarks)

mod_trust_all_plus_lum <- gam(trustworthiness ~ 
                                averageness_s * source * gender +
                                averageness_s * source * ethnicity + 
                                yaw + mean_lum_full + mean_lum_face, data = landmarks)

mod_trust_all_plus_lum_plus_grad <- gam(trustworthiness ~ 
                                          averageness_s * source * gender +
                                          averageness_s * source * ethnicity + 
                                          yaw + mean_lum_full + mean_lum_face + 
                                          mean_grad_mag_full + mean_grad_mag_face, data = landmarks)

#lm(trustworthiness ~ scale(averageness)*source, data = landmarks) |> summary()
summary(mod_trust_all_plus_lum)
summary(mod_trust_all_plus_lum_plus_grad)

anova(mod_trust, mod_trust_all_plus_lum, mod_trust_all_plus_lum_plus_grad)

mod_trust_all_plus_lum |> summary()

performance::check_model(mod_trust_all_plus_lum)

#as averageness increases, gan trustworthiness increases significantly compared to real, but not diffusion compared to real
landmarks |> 
  ggplot(aes(averageness_s, trustworthiness, colour = source)) + 
  geom_point(alpha = .35) +
  #geom_smooth(se = FALSE) +
  geom_smooth(method = "lm", se = FALSE, lty = 1)


lm_compare <- lm(trustworthiness ~ 
                                averageness_s * source * gender +
                                averageness_s * source * ethnicity + 
                                yaw + mean_lum_full + mean_lum_face, data = landmarks)

AIC(mod_trust_all_plus_lum)
AIC(lm_compare)
summary(mod_trust_all_plus_lum)$sp.criterion
summary(mod_trust_all_plus_lum)$r.sq
summary(lm_compare)$r.sq

##GAM for non-linearity
#gam(trustworthiness ~ source + s(averageness_s, by = source), data = landmarks) |> 
#  summary()

# the big model


mod_trust <- lm_compare
performance::check_model(mod_trust)

summary(mod_trust)

avg_vals <- c(-1, 0, 1)  # -1SD, mean, +1SD

test(emtrends(mod_trust, ~ source | gender, var = "averageness_s"))

test(emtrends(mod_trust, pairwise ~ gender | source, var = "averageness_s"))

emtrends(mod_trust, pairwise ~ source | gender, var = "averageness_s")$contrasts

emmeans(mod_trust, pairwise ~ source | gender | averageness_s, at = list(averageness_s = avg_vals))$contrasts
emmeans(mod_trust, ~ source | gender | averageness_s, at = list(averageness_s = avg_vals))
emmeans(mod_trust, pairwise ~ gender, at = list(averageness_s = avg_vals))

emmip(mod_trust,  ~ source | gender, var = "averageness_s")


test(emtrends(mod_trust, ~ source | ethnicity, var = "averageness_s"))

emtrends(mod_trust, pairwise ~ source | ethnicity, var = "averageness_s")$contrasts

contrasts <- emmeans(mod_trust, pairwise ~ source | ethnicity | averageness_s, 
        at = list(averageness_s = avg_vals))$contrasts


as_tibble(contrasts) |> select(-c(SE, df, t.ratio)) |> 
  pivot_wider(names_from = averageness_s, values_from = c(estimate, p.value)) |> 
  mutate(across(contains("estimate"), ~ round(.x, 2)),
         across(contains("value"), ~ round(.x, 3)))

png("images/trust_gender.png")
landmarks |> 
  mutate(source = case_when(source == "real" ~ "Real",
                            source == "gan" ~ "GAN",
                            source == "diffusion" ~ "Diffusion",
  )) |> 
  mutate(gender = case_when(gender == "female" ~ "Female",
                            .default = "Male")) |> 
  ggplot(aes(averageness_s, trustworthiness, colour = source)) + 
  geom_vline(xintercept = -1, lty = 2, alpha = .5) +
  geom_vline(xintercept =  0, lty = 2, alpha = .5) +
  geom_vline(xintercept =  1, lty = 2, alpha = .5) +
  geom_point(alpha = .35) +
  #geom_smooth(se = FALSE) +
  geom_smooth(method = "lm", se = FALSE) +
  facet_grid( ~ gender) +
  labs(x = "Averageness", y = "Trustworthiness", colour = "Face Source") +
  theme_bw() +
  theme(legend.position = "bottom", text = element_text(size = 18)) +
  lims(x = c(-3, 2.5))
dev.off()

png("images/trust_ethnicity.png")
landmarks |> 
  mutate(source = case_when(source == "real" ~ "Real",
                            source == "gan" ~ "GAN",
                            source == "diffusion" ~ "Diffusion",
  )) |> 
  mutate(ethnicity = case_when(ethnicity == "black" ~ "Black",
                               ethnicity == "eastAsian" ~ "East Asian",
                               ethnicity == "southAsian" ~ "South Asian",
                               ethnicity == "white" ~ "White",
                               )) |> 
  ggplot(aes(averageness_s, trustworthiness, colour = source)) + 
  geom_vline(xintercept = -1, lty = 2, alpha = .5) +
  geom_vline(xintercept =  0, lty = 2, alpha = .5) +
  geom_vline(xintercept =  1, lty = 2, alpha = .5) +
  geom_point(alpha = .35) +
  #geom_smooth(se = FALSE) +
  geom_smooth(method = "lm", se = FALSE) +
  facet_wrap( ~ ethnicity, ncol = 2) +
  labs(x = "Averageness", y = "Trustworthiness", colour = "Face Source") +
  theme_bw() +
  theme(legend.position = "bottom", text = element_text(size = 18)) +
  lims(x = c(-3, 2.5))
dev.off()


# why did mean Face luminance correlate with trust?

test(emtrends(mod_trust, ~ source, var = "mean_lum_face"))


mod_lum <- lm(trustworthiness ~ scale(mean_lum_face)*source, data = landmarks) 

mod_lum |> summary()


emmeans(mod_lum, ~ source)

test(emtrends(mod_lum, pairwise ~ source, var = 'mean_lum_face'))
test(emmeans(mod_lum, pairwise ~ source, var = 'mean_lum_face'))

ggplot(landmarks, aes(scale(mean_lum_face), trustworthiness, colour = source)) +
  geom_point() + geom_smooth(method = "lm")


## realism ----
#
#landmarks |> 
#  ggplot(aes(averageness_s, realism, colour = source)) + 
#  geom_point() + 
#  geom_smooth(method = "gam", se = FALSE)
#
#
#mod_realism_all <- gam(realism ~ averageness_s*source*gender +
#                                 averageness_s*source*ethnicity +
#                         yaw + mean_lum_full + mean_lum_face, data = landmarks)
#
#mod_realism_all_plus_mag <- gam(realism ~ averageness_s*source*gender +
#                                  averageness_s*source*ethnicity +
#                                  yaw + mean_lum_full + mean_lum_face +
#                                  mean_grad_mag_full + mean_grad_mag_face, data = landmarks)
#
#anova(mod_realism_all, mod_realism_all_plus_mag)
#
#gam(realism ~ source + s(averageness_s, by = source), data = landmarks) |> summary()
#  
#summary(mod_realism_all_plus_mag)
#
#
#emtrends(mod_realism_all, pairwise ~ source | gender, var = "averageness_s")$contrasts
#emtrends(mod_realism_all, pairwise ~ gender | source, var = "averageness_s")$contrasts
#
#emmeans(mod_realism_all, ~  source | gender | averageness_s, at = list(averageness_s = avg_vals))
#emmeans(mod_realism_all, ~  gender | source | averageness_s, at = list(averageness_s = avg_vals))
#
#emtrends(mod_realism_all, pairwise ~ source | ethnicity, var = "averageness_s")$contrasts
#emtrends(mod_realism_all, pairwise ~ ethnicity | source, var = "averageness_s")$contrasts
#
#emmeans(mod_realism_all, ~  source | ethnicity | averageness_s, 
#        at = list(averageness_s = avg_vals))
#
#landmarks |> 
#  ggplot(aes(averageness_s, realism, colour = source)) + 
#  geom_point(alpha = .35) +
#  #geom_smooth(se = FALSE) +
#  geom_smooth(method = "gam", se = FALSE) +
#  facet_grid( ~ gender) +
#  labs(x = "Averageness", y = "Realism") +
#  theme_bw() +
#  theme(legend.position = "bottom")
#
#landmarks |> 
#  ggplot(aes(averageness_s, realism, colour = source)) + 
#  geom_point(alpha = .35) +
#  #geom_smooth(se = FALSE) +
#  geom_smooth(method = "gam", se = FALSE) +
#  facet_wrap( ~ ethnicity, ncol = 2) +
#  labs(x = "Averageness", y = "Realism") +
#  theme_bw() +
#  theme(legend.position = "bottom")




bind_rows(
  landmarks |> 
    arrange(averageness) |> 
    head(3), 
  landmarks |> 
    arrange(desc(averageness)) |> 
    head(3),
  landmarks |> 
    arrange(averageness) |> 
    rowid_to_column("index") |>
    filter(index %in% c(599,600, 601))) |> 
    select(image, averageness, trustworthiness)





# ----

mod_lum <- landmarks |> 
  gam(trustworthiness ~ source * mean_lum_face, data = _) 

mod_lum|> summary()

emmeans(mod_lum, pairwise ~ source)
emtrends(mod_lum, pairwise ~ source, var = "mean_lum_face")

landmarks |> 
  ggplot(aes(mean_lum_face, colour = source)) +
  geom_density()

landmarks |> 
  ggplot(aes(source, mean_lum_face, colour = source)) +
  geom_boxplot()

landmarks |> 
  ggplot(aes(trustworthiness, mean_lum_face, colour = source)) +
  geom_point() +
  geom_smooth(method = "lm")

landmarks |> 
  ggplot(aes(averageness, mean_lum_face, colour = source)) +
  geom_point() +
  geom_smooth(method = "lm")



#the big comparison

test(emtrends(mod_trust, ~ gender | source | ethnicity , var = "averageness_s"))

#emtrends(mod_trust, pairwise ~ source | gender | ethnicity, var = "averageness_s")$contrasts
emtrends(mod_trust, pairwise ~ gender | source | ethnicity, var = "averageness_s")$contrasts

contrasts <- emmeans(mod_trust, pairwise ~ source | gender | ethnicity | averageness_s, 
                     at = list(averageness_s = avg_vals))$contrasts


landmarks |> 
  mutate(source = case_when(source == "real" ~ "Real",
                            source == "gan" ~ "GAN",
                            source == "diffusion" ~ "Diffusion",
  )) |> 
  mutate(ethnicity = case_when(ethnicity == "black" ~ "Black",
                               ethnicity == "eastAsian" ~ "East Asian",
                               ethnicity == "southAsian" ~ "South Asian",
                               ethnicity == "white" ~ "White",
  )) |> 
  ggplot(aes(averageness_s, trustworthiness, colour = source, lty = gender)) + 
  geom_vline(xintercept = -1, lty = 2, alpha = .5) +
  geom_vline(xintercept =  0, lty = 2, alpha = .5) +
  geom_vline(xintercept =  1, lty = 2, alpha = .5) +
  geom_point(alpha = .35) +
  #geom_smooth(se = FALSE) +
  geom_smooth(method = "lm", se = FALSE) +
  facet_wrap( ~ ethnicity, ncol = 2) +
  labs(x = "Averageness", y = "Trustworthiness", colour = "Face Source") +
  theme_bw() +
  theme(legend.position = "bottom", text = element_text(size = 18)) +
  lims(x = c(-3, 2.5))
