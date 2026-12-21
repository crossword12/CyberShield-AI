# Dictionnaire des donnees UNSW-NB15

## Source
- Universite : UNSW Canberra
- Source officielle : https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Copie utilisee : https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small
- Documentation des variables : https://huggingface.co/datasets/Mouwiya/UNSW-NB15/blob/main/NUSW-NB15_features.csv

## Variables

| Variable | Description |
|---|---|
| id | Identifiant de l'observation (exclu) |
| dur | Duree de la connexion |
| proto | Protocole reseau |
| service | Service reseau |
| state | Etat de la connexion |
| spkts / dpkts | Nombre de paquets par direction |
| sbytes / dbytes | Volume en octets par direction |
| rate | Debut de paquets (definition exacte a confirmer) |
| sttl / dttl | Valeurs TTL source et destination |
| sload / dload | Debit binaire par direction |
| sloss / dloss | Paquets retransmis ou perdus |
| sinpkt / dinpkt | Intervalle entre paquets |
| sjit / djit | Variation temporelle des paquets |
| swin / dwin | Fenetres TCP |
| stcpb / dtcpb | Numeros de sequence TCP initiaux |
| tcprtt | Temps aller-retour de l'etablissement TCP |
| synack | Intervalle entre SYN et SYN-ACK |
| ackdat | Intervalle entre SYN-ACK et ACK |
| smean / dmean | Taille moyenne des paquets |
| trans_depth | Profondeur des transactions HTTP |
| response_body_len | Taille du contenu HTTP |
| ct_srv_src | Connexions avec meme service et source |
| ct_srv_dst | Connexions avec meme service et destination |
| ct_state_ttl | Compteur associe aux etats et TTL |
| ct_dst_ltm | Connexions vers une meme destination |
| ct_src_ltm | Connexions depuis une meme source |
| ct_src_dport_ltm | Connexions avec meme source et port destination |
| ct_dst_sport_ltm | Connexions avec meme destination et port source |
| ct_dst_src_ltm | Connexions avec meme source et destination |
| is_ftp_login | Indicateur de connexion FTP |
| ct_ftp_cmd | Compteur de flux contenant des commandes FTP |
| ct_flw_http_mthd | Compteur de flux avec methodes HTTP |
| is_sm_ips_ports | Indicateur d'egalite des IP et ports |
| attack_cat | Categorie d'attaque (exclue) |
| label | Classe cible |

## Classes

- 0 : trafic normal
- 1 : attaque

## Pretraitement

- Suppression des doublons et chevauchements
- Exclusion de id et attack_cat
- Separation train, validation et test
- Encodage One-Hot des variables categorielles
- Standardisation des variables numeriques
- Ajustement des transformations uniquement sur le train

Nombre de caracteristiques initiales : 42
Nombre de caracteristiques transformees : 194
