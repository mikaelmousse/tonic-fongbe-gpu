# ToNiC — Tone-Noise-Calibrated factorised CTC

## Problème
Données : (x, ỹ, s) où x audio, ỹ transcription tonale observée, s identifiant de locuteur. ỹ = (segments c₁..c_U, tons τ̃ sur chaque voyelle).
Constat d'audit : le contenu segmental est stable entre transcriptions indépendantes d'un même texte, mais 4,1 % des tons diffèrent ;
86 % des désaccords sont H↔U ; la densité de marquage varie avec le locuteur au-delà du hasard (40 % des locuteurs |z|>3).
Hypothèse de bruit : le ton observé τ̃ dépend du ton vrai τ par une matrice de transition T_s propre au lot de transcription,
approché par le locuteur s (chaque locuteur est transcrit par lots) : P(τ̃ | τ, s) = T_s[τ, τ̃]. Le contenu segmental est supposé non bruité.

## Architecture
1. Encodeur SSL gelé (mHuBERT-147, couche 7) : h⁰_t ∈ R^768, 50 Hz. Normalisation (moyenne/écart-type du train).
2. Encodeur aval : empilement ×2 (25 Hz) → Linear(1536→256) → GELU → BiLSTM 2×(256×2) → z_t ∈ R^512.
3. Tête segmentale : p_b(k | t) = softmax(W_b z_t), k ∈ {∅, #, 22 consonnes, 7 voyelles} (31 classes).
4. Branche prosodique : p_t = [log F0 normalisé par énoncé, voisement, Δlog F0, log-énergie normalisée] (50 Hz)
   → Conv1d(4→64,k5) → GELU → Conv1d(64→64,k5,stride 2) → g_t ∈ R^64 (champ réceptif ≈ 180 ms ≈ une syllabe).
5. Tête tonale : p_τ(τ | t) = softmax(W₂ GELU(W₁[z_t; g_t])), τ ∈ {H, L, R, F, U}.
6. Émission factorisée (inventaire composite de 59 symboles) :
   log p(∅|t)=log p_b(∅|t) ; log p(c|t)=log p_b(c|t) (consonne, #) ; log p(v,τ|t) = log p_b(v|t) + log p_τ(τ|t).
   Σ_k p = Σ_{non-voy} p_b + Σ_v p_b(v) Σ_τ p_τ(τ) = 1 : distribution normalisée, CTC standard applicable.

## Calibration du bruit tonal (entraînement seulement)
T_s = (1−ε_s) I + ε_s Q,  ε_s = ε_max σ(a + b_s),  Q_{ij} = exp(q_ij)/Σ_{j'≠i} exp(q_ij') (i≠j), Q_ii = 0.
Émission bruitée : log p̃(v, τ̃ | t, s) = log p_b(v|t) + log Σ_τ p_τ(τ|t) T_s[τ, τ̃].
Perte : L = −log Σ_{π∈B⁻¹(ỹ)} Π_t p̃(π_t | t, s) + λ_ε E_batch[ε_s] + λ_b ‖b‖²/S.
Inférence : p_τ propre (sans T).

Justification. (i) Si chaque étiquette est émise sur une seule trame (CTC « à pics »), la correction par trame est exacte :
P(ỹ|x,s) = Σ_y P(y|x) Π_i T_s[τ_i, τ̃_i] = Σ_π Π_t p̃(π_t). Sinon c'est une approximation (corruption indépendante par trame).
(ii) Correction « forward » (Patrini et al., 2017) : si T_s est connue et inversible, le minimiseur de la perte corrigée sur données bruitées
coïncide avec celui de la perte propre — la tête tonale apprend P(τ|x) et non P(τ̃|x).
(iii) Identifiabilité : T_s seule n'est pas identifiable à partir des données bruitées ; trois choix la contraignent :
partage de Q entre locuteurs (seule l'intensité ε_s varie), pénalité λ_ε qui favorise l'explication par l'acoustique
(principe du bruit minimal), et échauffement de W époques sans T pour que p_τ capte d'abord le signal acoustique majoritaire.
Un écart de marquage propre à un locuteur, non expliqué par son signal, est alors absorbé par ε_s plutôt que par la tête tonale.

## Complexité
Encodeur aval + têtes ≈ 3,1 M paramètres (+ S+26 paramètres de bruit, supprimés à l'inférence). Coût du module de bruit :
O(T·25) par énoncé (produit 5×5), négligeable devant le BiLSTM O(T·d²). Coût d'inférence dominé par l'encodeur SSL tronqué à 7 couches.

## Algorithme d'entraînement
pour époque e = 1..E :
  activer T si e > W (ToNiC)
  pour lot (X, P, ỹ, s) trié par longueur :
     z = Enc(norm(X)) ; lb = log p_b(z) ; lt = log p_τ([z; Pros(P)])
     si T actif : lt ← logsumexp_τ(lt_τ + log T_s[τ, ·])
     émission composite ; L = CTC(émission, ỹ) + λ_ε mean(ε_s) + λ_b‖b‖²
     AdamW, OneCycle, clip 5
  évaluer SER (dev, locuteurs inconnus), garder le meilleur
Inférence : décodage glouton CTC sur l'émission composite propre ; NFD.
