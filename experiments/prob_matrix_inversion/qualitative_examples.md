# Qualitative inversion examples

Five SemCor pairs, five SWORDS swaps and five NRB Raw-error cases. Selected descriptively after evaluation; these are not a representative accuracy sample. Top MLM probabilities and Euclidean nearest embedding tokens are shown without a fluency filter.

## SemCor homonym: remain

But bitterness had more cause to **remain** , even increasingly to corrode .

Pool index 1027; focal input position 7.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | remain (0.878), persist (0.041), exist (0.015), grow (0.013), linger (0.008) | remain (0.000), remained (0.670), remains (0.817), stay (0.896), remaining (0.948) |
| MASK | rise (0.106), grow (0.081), burn (0.067), rage (0.031), anger (0.030) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | rise (0.234), grow (0.145), burn (0.114), build (0.051), stir (0.050) | arise (10.624), adhere (10.626), roam (10.632), vowed (10.632), replicate (10.634) |
| Inv-Unigram | . (0.147), the (0.026), , (0.015), " (0.012), and (0.012) | [MASK] (1.853), [SEP] (2.268), be (2.371), . (2.374), ; (2.388) |
| Inv-Simplex | rise (0.172), grow (0.126), burn (0.052), swell (0.047), build (0.029) | [unused111] (0.782), [unused620] (0.782), [unused100] (0.783), [unused116] (0.783), [unused301] (0.783) |

Cousin Joshua Dover decided to **remain** with the Reverend and poor Isaac Pitt until life passed away - and he was hurt so badly he did not seem for long in this world .

Pool index 425; focal input position 6.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | remain (0.817), stay (0.152), leave (0.012), live (0.006), go (0.004) | remain (0.000), remained (0.670), remains (0.817), stay (0.896), remaining (0.948) |
| MASK | stay (0.549), live (0.291), be (0.045), remain (0.037), sit (0.005) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | stay (0.532), live (0.253), remain (0.088), be (0.029), sit (0.007) | [MASK] (10.731), ##iver (10.809), ##iff (10.826), ##matic (10.832), ##nic (10.838) |
| Inv-Unigram | , (0.086), . (0.057), - (0.056), the (0.049), and (0.046) | [MASK] (1.517), [SEP] (2.080), [CLS] (2.160), ##´ (2.192), ය (2.205) |
| Inv-Simplex | stay (0.445), live (0.348), be (0.059), remain (0.050), sit (0.007) | [SEP] (0.923), ##宣 (0.939), ය (0.945), [MASK] (0.946), 禾 (0.948) |

## SemCor homonym: read

Be it enacted by the Senate and House of Representatives of the United States of America in Congress assembled , That the Act of July 3 , 1952 ( 66 Stat. 328 ) as amended ( 42 U. S. C. 1952 - 1958 ) , is further amended to **read** as follows :

Pool index 857; focal input position 54.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | be (0.554), read (0.287), pass (0.030), act (0.025), amend (0.007) | read (0.000), reading (0.925), reads (0.986), writer (1.224), write (1.229) |
| MASK | be (0.715), become (0.126), read (0.024), act (0.017), it (0.011) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | act (0.724), , (0.089), . (0.012), as (0.011), ... (0.010) | [CLS] (11.317), [MASK] (11.321), stated (11.327), study (11.328), prime (11.330) |
| Inv-Unigram | . (0.226), and (0.038), , (0.036), - (0.023), ##l (0.019) | [MASK] (1.235), [SEP] (1.920), [CLS] (1.929), . (2.072), ##´ (2.076) |
| Inv-Simplex | be (0.746), become (0.120), act (0.019), read (0.018), it (0.012) | [MASK] (0.428), [SEP] (1.151), ##´ (1.277), 禾 (1.283), 事 (1.286) |

The American Bishops assembled at the Third Plenary Council of Baltimore urged the Catholic people to **read** the Holy Bible .

Pool index 1315; focal input position 18.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | read (1.000), reading (0.000), hear (0.000), learn (0.000), write (0.000) | read (0.000), reading (0.925), reads (0.986), writer (1.224), write (1.229) |
| MASK | accept (0.263), follow (0.158), embrace (0.054), learn (0.034), read (0.032) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | . (1.000), , (0.000), the (0.000), ; (0.000), ... (0.000) | [MASK] (10.989), [SEP] (11.057), against (11.070), to (11.071), understand (11.078) |
| Inv-Unigram | the (0.076), . (0.074), in (0.053), and (0.032), of (0.031) | [MASK] (1.441), [SEP] (1.981), ##‘ (2.053), 宀 (2.056), ##‐ (2.065) |
| Inv-Simplex | accept (0.267), follow (0.155), embrace (0.053), learn (0.034), read (0.032) | [MASK] (0.239), [SEP] (1.284), ##´ (1.418), 禾 (1.427), ##\ (1.428) |

## SemCor homonym: refer

In such a world the words `` matter '' and `` spirit '' both **referred** to directly known realities in the common experience of all .

Pool index 90; focal input position 19.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | referred (0.975), were (0.004), meant (0.004), refers (0.004), refer (0.003) | referred (0.000), refers (0.935), refer (1.002), referring (1.003), describes (1.164) |
| MASK | refer (0.966), refers (0.009), apply (0.005), correspond (0.005), referred (0.003) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | refer (0.960), reference (0.011), refers (0.009), referring (0.007), referred (0.002) | opposed (10.578), compared (10.605), attributed (10.615), referring (10.630), reduced (10.631) |
| Inv-Unigram | the (0.192), and (0.156), , (0.130), of (0.103), a (0.039) | [MASK] (1.262), [SEP] (1.875), ##´ (1.970), ᅢ (1.972), ##‿ (1.980) |
| Inv-Simplex | refer (0.961), refers (0.007), apply (0.007), correspond (0.006), relate (0.005) | ##宣 (0.772), [unused111] (0.772), [unused620] (0.773), [unused301] (0.773), [unused116] (0.773) |

In the discussion which follows , the time average of the radio emission will be **referred** to as the constant component , and the superimposed periodic variation will be called the variable component .

Pool index 215; focal input position 16.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | referred (0.981), called (0.007), known (0.004), denoted (0.002), given (0.001) | referred (0.000), refers (0.935), refer (1.002), referring (1.003), describes (1.164) |
| MASK | referred (0.999), refer (0.000), refers (0.000), written (0.000), related (0.000) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | referred (0.999), refer (0.000), refers (0.000), denoted (0.000), called (0.000) | referred (11.622), refers (11.622), refer (11.657), " (11.681), referring (11.683) |
| Inv-Unigram | . (0.091), in (0.069), - (0.053), the (0.036), and (0.028) | [MASK] (3.596), [SEP] (3.867), [CLS] (3.890), ##´ (3.935), 禾 (3.951) |
| Inv-Simplex | referred (0.999), refer (0.000), refers (0.000), written (0.000), proportional (0.000) | [MASK] (0.671), [SEP] (1.025), ##´ (1.084), 禾 (1.085), 事 (1.089) |

## SemCor homonym: love

His father , a professional engraver and an amateur landscape painter , took his sons on numerous hunting expeditions , and imparted to them his knowledge and **love** of nature .

Pool index 638; focal input position 30.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | love (0.995), passion (0.002), admiration (0.001), appreciation (0.001), interest (0.000) | love (0.000), loved (1.039), loves (1.071), beautiful (1.094), want (1.124) |
| MASK | love (0.394), appreciation (0.329), knowledge (0.096), admiration (0.038), experience (0.034) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | . (0.111), , (0.015), the (0.015), " (0.010), and (0.008) | [MASK] (11.191), ##ga (11.225), speedway (11.227), lighting (11.238), ##ca (11.240) |
| Inv-Unigram | the (0.088), in (0.061), , (0.051), and (0.029), of (0.027) | [MASK] (1.860), [SEP] (2.279), ##‖ (2.345), ’ (2.350), ය (2.350) |
| Inv-Simplex | love (0.396), appreciation (0.351), knowledge (0.070), admiration (0.050), experience (0.037) | ##宣 (0.906), ය (0.915), 事 (0.917), 禾 (0.918), ##古 (0.921) |

This may just be pride in my adopted State of Washington , but certainly I **love** to visit their mound cities near Yakima and Prosser in July or August , when the bees are in their most active period .

Pool index 256; focal input position 16.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | love (0.904), like (0.080), miss (0.007), prefer (0.002), get (0.001) | love (0.000), loved (1.039), loves (1.071), beautiful (1.094), want (1.124) |
| MASK | want (0.395), get (0.147), like (0.069), plan (0.053), prefer (0.041) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | want (0.348), get (0.113), like (0.073), need (0.055), have (0.053) | ##tar (10.418), babe (10.430), dale (10.432), [MASK] (10.438), stare (10.441) |
| Inv-Unigram | , (0.088), and (0.063), - (0.043), . (0.037), : (0.032) | [MASK] (2.359), [SEP] (2.792), [CLS] (2.811), ##´ (2.842), ##־ (2.850) |
| Inv-Simplex | want (0.375), get (0.143), like (0.059), plan (0.054), intend (0.048) | [SEP] (0.873), ##宣 (0.885), 1982 (0.891), 1986 (0.892), 1993 (0.893) |

## SemCor homonym: center

In she has it in for George dominant stress will ordinarily be on in , where the notion of stored up antipathy seems to **center** .

Pool index 962; focal input position 28.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | center (0.923), centre (0.006), end (0.006), be (0.006), cross (0.006) | center (0.000), centre (0.735), centers (0.924), central (1.108), facility (1.145) |
| MASK | exist (0.151), fail (0.079), apply (0.062), persist (0.057), be (0.051) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | exist (0.158), persist (0.080), be (0.077), dominate (0.048), disappear (0.039) | [MASK] (10.675), beat (10.721), " (10.727), ##ω (10.735), joyce (10.737) |
| Inv-Unigram | . (0.097), the (0.053), to (0.044), of (0.043), - (0.040) | [MASK] (0.828), [SEP] (1.611), 禾 (1.708), ##´ (1.722), ##\ (1.727) |
| Inv-Simplex | exist (0.154), be (0.064), apply (0.061), persist (0.049), fail (0.048) | 1982 (0.825), 1986 (0.825), 1985 (0.832), 史 (0.833), create (0.833) |

By fall , 443 survivors of this arduous journey were clustered about Fort Snelling , but most of them were sent on to Galena and St. Louis , with a few going as far as Vevay , Indiana , a notable Swiss **center** in the United States .

Pool index 710; focal input position 52.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | center (0.943), centre (0.026), town (0.007), city (0.004), settlement (0.003) | center (0.000), centre (0.735), centers (0.924), central (1.108), facility (1.145) |
| MASK | town (0.406), settlement (0.179), village (0.129), city (0.085), community (0.046) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | town (0.703), city (0.182), fort (0.036), site (0.010), camp (0.007) | [MASK] (10.493), presence (10.622), nearby (10.625), within (10.625), style (10.628) |
| Inv-Unigram | . (0.039), the (0.021), ) (0.018), , (0.012), of (0.009) | [MASK] (2.265), [CLS] (2.500), [SEP] (2.575), the (2.668), ##‿ (2.694) |
| Inv-Simplex | town (0.396), settlement (0.189), village (0.131), city (0.081), community (0.046) | [MASK] (0.146), [SEP] (1.347), ##´ (1.502), ##\ (1.511), 禾 (1.512) |

## SWORDS swap: human score=0.00

Even if you did find this vampire cat, he’d tear you apart! If he got your girl, she’s **probably** dead!” I shook him off and squeezed between two dancing nymphs, getting almost to the edge of the dance floor.

Pool index 2095; focal input position 26.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | probably (0.922), likely (0.031), ll (0.028), bloody (0.003), will (0.003) | probably (0.000), likely (0.836), possibly (0.880), perhaps (0.898), apparently (0.900) |
| MASK | already (0.639), not (0.084), probably (0.081), still (0.074), fucking (0.018) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | already (0.811), probably (0.058), still (0.039), not (0.028), definitely (0.012) | [MASK] (10.869), coven (10.950), ##not (10.955), occupy (10.958), not (10.963) |
| Inv-Unigram | . (0.101), the (0.026), , (0.022), " (0.015), of (0.015) | [MASK] (1.078), [SEP] (1.842), [CLS] (1.866), . (1.947), ##´ (1.957) |
| Inv-Simplex | already (0.636), probably (0.087), not (0.078), still (0.059), fucking (0.024) | [SEP] (0.856), ##9 (0.906), soldiers (0.910), ##8 (0.912), ##7 (0.913) |

Even if you did find this vampire cat, he’d tear you apart! If he got your girl, she’s **surely** dead!” I shook him off and squeezed between two dancing nymphs, getting almost to the edge of the dance floor.

Pool index 2179; focal input position 26.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | surely (0.990), certainly (0.004), likely (0.002), probably (0.001), sure (0.001) | surely (0.000), certainly (1.026), obviously (1.071), undoubtedly (1.133), [unused566] (1.135) |
| MASK | already (0.639), not (0.084), probably (0.081), still (0.074), fucking (0.018) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | already (0.659), probably (0.100), not (0.084), still (0.033), all (0.019) | [MASK] (10.322), much (10.361), she (10.364), to (10.365), her (10.372) |
| Inv-Unigram | . (0.176), , (0.165), of (0.092), the (0.046), a (0.039) | [MASK] (1.724), [SEP] (2.230), ##‘ (2.281), 禾 (2.287), ##宣 (2.289) |
| Inv-Simplex | already (0.659), probably (0.080), not (0.071), still (0.057), fucking (0.022) | ##宣 (0.882), ය (0.886), 禾 (0.887), 事 (0.890), ##´ (0.890) |

## SWORDS swap: human score=0.00

You wouldn't believe half of the shit I've seen, even when I was straight. It was a Friday **night.** Rachel and I went out to dinner, and when we finished, she saw that there was a message on her cell phone.

Pool index 2103; focal input position 25.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | night (0.997), evening (0.001), weekend (0.001), date (0.000), day (0.000) | night (0.000), evening (0.883), day (0.931), morning (1.018), afternoon (1.054) |
| MASK | night (0.883), afternoon (0.057), evening (0.040), morning (0.018), dinner (0.000) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | . (0.569), i (0.218), me (0.110), ' (0.012), was (0.008) | [SEP] (11.487), magic (11.506), [MASK] (11.509), ritual (11.511), lines (11.513) |
| Inv-Unigram | , (0.085), . (0.063), in (0.033), : (0.028), the (0.021) | [MASK] (1.449), [SEP] (2.092), ァ (2.157), 禾 (2.163), ##\ (2.168) |
| Inv-Simplex | night (0.903), afternoon (0.044), evening (0.037), morning (0.015), dinner (0.000) | [SEP] (0.855), ##9 (0.902), 1986 (0.903), 1982 (0.903), 1993 (0.905) |

You wouldn't believe half of the shit I've seen, even when I was straight. It was a Friday **gloom** Rachel and I went out to dinner, and when we finished, she saw that there was a message on her cell phone.

Pool index 2207; focal input position 25.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | gloom (0.779), day (0.091), night (0.030), late (0.027), friday (0.007) | gloom (0.000), sadness (1.095), [unused162] (1.098), [unused145] (1.101), [unused29] (1.101) |
| MASK | night (0.883), afternoon (0.057), evening (0.040), morning (0.018), dinner (0.000) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | night (0.897), afternoon (0.049), evening (0.034), morning (0.018), dinner (0.000) | [MASK] (9.864), [SEP] (9.886), [CLS] (9.887), circus (9.891), ##zo (9.896) |
| Inv-Unigram | . (0.044), ) (0.025), the (0.019), " (0.012), , (0.011) | [CLS] (4.535), [MASK] (4.592), [SEP] (4.710), muttered (4.740), was (4.756) |
| Inv-Simplex | night (0.897), afternoon (0.048), evening (0.038), morning (0.016), dinner (0.000) | [SEP] (0.874), . (0.953), [MASK] (0.958), ##9 (0.959), the (0.963) |

## SWORDS swap: human score=0.00

"To play to win in technology, you innovate and you lead," he said. But manufacturing technology products is a costly and cyclical **business.** In June, IBM announced that it was taking a charge of more than $2 billion against earnings.

Pool index 2088; focal input position 31.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | business (0.999), operation (0.000), company (0.000), job (0.000), process (0.000) | business (0.000), businesses (1.058), company (1.092), work (1.152), commercial (1.164) |
| MASK | process (0.879), business (0.050), task (0.007), operation (0.005), endeavor (0.004) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | process (0.895), business (0.055), operation (0.005), effort (0.003), job (0.003) | international (10.387), keyboards (10.405), mistress (10.407), representatives (10.408), superior (10.409) |
| Inv-Unigram | . (0.067), , (0.032), in (0.023), to (0.023), the (0.023) | [MASK] (0.781), [SEP] (1.606), ☉ (1.719), 禾 (1.720), ャ (1.724) |
| Inv-Simplex | process (0.865), business (0.042), task (0.011), exercise (0.006), operation (0.005) | [SEP] (0.872), 1986 (0.898), ##9 (0.898), 1982 (0.900), ##7 (0.901) |

"To play to win in technology, you innovate and you lead," he said. But manufacturing technology products is a costly and cyclical **calling** In June, IBM announced that it was taking a charge of more than $2 billion against earnings.

Pool index 2154; focal input position 31.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | calling (0.926), call (0.022), business (0.014), process (0.005), challenge (0.003) | calling (0.000), calls (0.920), call (1.004), called (1.058), asking (1.239) |
| MASK | process (0.879), business (0.050), task (0.007), operation (0.005), endeavor (0.004) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | process (0.986), business (0.003), cycle (0.001), procedure (0.001), step (0.001) | [MASK] (10.305), of (10.381), fluid (10.386), documents (10.391), ##son (10.391) |
| Inv-Unigram | . (0.165), the (0.146), " (0.060), as (0.059), , (0.048) | [MASK] (2.514), [SEP] (2.892), ‘ (2.922), 禾 (2.927), – (2.932) |
| Inv-Simplex | process (0.869), business (0.041), task (0.011), exercise (0.006), operation (0.005) | [SEP] (0.886), 1986 (0.895), 1982 (0.896), ##宣 (0.898), 1993 (0.901) |

## SWORDS swap: human score=0.00

She returned to her watch, regarding her own reflection in the long window. Mahogany-black curly **hair,** cut short in the typical military style framed a careworn, dark-skinned face. It was not an attractive face right now; her ebony eyes shadowed by hours on the watch, full lips pursed with frustration.

Pool index 2335; focal input position 20.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | hair (0.987), haired (0.004), skin (0.002), curls (0.001), . (0.000) | hair (0.000), skin (1.161), clothing (1.166), clothes (1.183), haired (1.206) |
| MASK | hair (0.815), locks (0.134), curls (0.016), strands (0.016), hairs (0.004) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | hair (0.806), locks (0.151), curls (0.015), strands (0.005), waves (0.003) | ##cht (10.497), ##xious (10.504), ##static (10.512), ##ig (10.516), ##hea (10.521) |
| Inv-Unigram | . (0.119), the (0.030), " (0.020), , (0.016), of (0.014) | [MASK] (1.647), [SEP] (2.146), [CLS] (2.170), says (2.277), 宀 (2.278) |
| Inv-Simplex | hair (0.859), locks (0.110), curls (0.011), strands (0.008), bangs (0.002) | ##宣 (0.860), ය (0.864), 史 (0.865), ##古 (0.869), 禾 (0.871) |

She returned to her watch, regarding her own reflection in the long window. Mahogany-black curly **grass** cut short in the typical military style framed a careworn, dark-skinned face. It was not an attractive face right now; her ebony eyes shadowed by hours on the watch, full lips pursed with frustration.

Pool index 2619; focal input position 20.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | grass (0.893), hair (0.094), grasses (0.001), lawn (0.001), wheat (0.001) | grass (0.000), grasses (1.121), vegetation (1.162), trees (1.185), 1913 (1.208) |
| MASK | hair (0.815), locks (0.134), curls (0.016), strands (0.016), hairs (0.004) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | hair (0.972), makeup (0.002), black (0.001), eyes (0.001), curls (0.001) | [MASK] (10.956), [CLS] (10.987), ##mun (11.049), ##iary (11.077), ##lining (11.081) |
| Inv-Unigram | hair (0.421), locks (0.297), strands (0.140), curls (0.038), hairs (0.021) | [MASK] (0.594), [SEP] (1.551), [CLS] (1.659), ##´ (1.684), ##\ (1.688) |
| Inv-Simplex | hair (0.829), locks (0.126), curls (0.014), strands (0.014), hairs (0.003) | [MASK] (0.255), [SEP] (1.282), ##´ (1.404), 禾 (1.413), ##\ (1.413) |

## SWORDS swap: human score=0.00

She screamed, "I haven't socialized with Terra's elite for most of my life! I haven't socialized with **hardly** anyone for hardly any of my life! And I invite a neighbor, one nice, lonely man --"

Pool index 2345; focal input position 29.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | hardly (0.861), any (0.046), ... (0.039), quite (0.017), - (0.003) | hardly (0.000), barely (0.909), scarcely (0.940), [unused398] (1.125), [unused93] (1.126) |
| MASK | just (0.468), ... (0.299), any (0.075), almost (0.022), even (0.012) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | even (0.690), not (0.087), ever (0.054), actually (0.040), really (0.030) | [MASK] (10.459), ##´ (10.598), ##』 (10.605), ##」 (10.606), ##‡ (10.606) |
| Inv-Unigram | , (0.078), - (0.048), . (0.046), and (0.041), the (0.038) | [MASK] (0.679), [SEP] (1.557), [CLS] (1.649), ##´ (1.713), ァ (1.729) |
| Inv-Simplex | just (0.469), ... (0.298), any (0.074), almost (0.021), even (0.013) | [MASK] (0.175), [SEP] (1.333), ##´ (1.463), ##\ (1.471), 禾 (1.473) |

She screamed, "I haven't socialized with Terra's elite for most of my life! I haven't socialized with **seldom** anyone for hardly any of my life! And I invite a neighbor, one nice, lonely man --"

Pool index 2655; focal input position 29.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | seldom (0.418), hardly (0.116), ... (0.075), rarely (0.030), such (0.027) | seldom (0.000), rarely (0.769), frequently (1.031), commonly (1.096), occasionally (1.101) |
| MASK | just (0.468), ... (0.299), any (0.075), almost (0.022), even (0.012) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | ... (0.988), - (0.007), damn (0.000), ? (0.000), " (0.000) | mostly (11.019), their (11.021), , (11.029), los (11.030), usually (11.031) |
| Inv-Unigram | . (0.135), the (0.016), , (0.015), " (0.012), and (0.008) | [MASK] (1.070), [SEP] (1.748), [CLS] (1.859), 禾 (1.873), ##´ (1.878) |
| Inv-Simplex | just (0.468), ... (0.299), any (0.075), almost (0.021), even (0.012) | [MASK] (0.130), [SEP] (1.358), ##´ (1.515), ##\ (1.524), 禾 (1.525) |

## NRB Raw-error example: gold=ORG, Raw=PER

In 2002 , **Knight** paid $ 1.5 million to settle regulatory charges of violations such as not respecting posted quotes .

Pool index 3759; focal input position 4.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | knight (0.989), he (0.001), the (0.000), it (0.000), . (0.000) | knight (0.000), knights (1.015), richard (1.143), soldiers (1.156), 1983 (1.161) |
| MASK | he (0.116), it (0.084), google (0.063), microsoft (0.041), congress (0.018) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | he (0.441), she (0.043), it (0.010), they (0.009), the (0.007) | [MASK] (10.547), awards (10.620), award (10.631), trophy (10.646), trophies (10.649) |
| Inv-Unigram | . (0.132), the (0.028), " (0.016), , (0.015), and (0.010) | [MASK] (0.634), [SEP] (1.524), ##´ (1.691), ##\ (1.693), ය (1.696) |
| Inv-Simplex | he (0.106), it (0.096), google (0.068), microsoft (0.042), congress (0.016) | [MASK] (0.498), [SEP] (1.122), ##´ (1.221), 禾 (1.225), 事 (1.227) |

## NRB Raw-error example: gold=PER, Raw=ORG

By 1923 **Coventry** was one of the most consistent full forwards in the league and would remain the club 's leading goal kicker for the next five seasons , as well as playing in three losing grand final sides .

Pool index 3906; focal input position 3.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | coventry (0.996), he (0.001), his (0.000), ##e (0.000), morris (0.000) | coventry (0.000), birmingham (0.994), warwickshire (1.013), [unused439] (1.040), [unused613] (1.040) |
| MASK | he (0.893), smith (0.002), brown (0.002), she (0.001), anderson (0.001) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | he (0.923), smith (0.004), watts (0.001), williams (0.001), dalton (0.001) | summer (10.312), jefferson (10.313), towers (10.318), ##御 (10.318), carter (10.319) |
| Inv-Unigram | he (0.787), smith (0.005), brown (0.003), wilson (0.002), williams (0.002) | [MASK] (0.989), [SEP] (1.824), ##´ (1.868), [CLS] (1.877), ᆼ (1.880) |
| Inv-Simplex | he (0.857), brown (0.002), smith (0.002), kelly (0.001), anderson (0.001) | ##宣 (0.817), ය (0.829), 禾 (0.831), 事 (0.833), 史 (0.837) |

## NRB Raw-error example: gold=ORG, Raw=LOC

Its proponents counter that the **Duluth** model is effective and makes best use of scarce resources .

Pool index 3737; focal input position 6.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | duluth (0.967), minneapolis (0.002), minnesota (0.001), portage (0.001), city (0.001) | duluth (0.000), [unused266] (1.114), [unused304] (1.115), [unused613] (1.115), [unused162] (1.115) |
| MASK | new (0.019), current (0.010), economic (0.010), alternative (0.009), latter (0.006) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | new (0.020), alternative (0.012), economic (0.010), current (0.009), proposed (0.007) | [MASK] (11.261), [CLS] (11.295), [SEP] (11.399), phoenix (11.411), many (11.413) |
| Inv-Unigram | new (0.005), project (0.004), alternative (0.004), current (0.004), consensus (0.004) | [MASK] (0.756), [SEP] (1.600), [CLS] (1.713), ##´ (1.755), ##& (1.755) |
| Inv-Simplex | new (0.014), economic (0.009), alternative (0.009), current (0.008), resource (0.007) | ##宣 (0.829), ය (0.840), 禾 (0.843), 事 (0.843), 史 (0.846) |

## NRB Raw-error example: gold=PER, Raw=ORG

In the final fixture of their tour **Shrewsbury** scored another double century to finish with 721 runs at 65.54 , 500 more than anyone else .

Pool index 3828; focal input position 8.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | shrewsbury (0.872), the (0.030), they (0.019), he (0.005), shropshire (0.005) | shrewsbury (0.000), shropshire (1.015), [unused128] (1.016), [unused251] (1.017), [unused548] (1.017) |
| MASK | he (0.850), they (0.023), she (0.016), australia (0.002), england (0.001) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | he (0.884), she (0.012), they (0.010), smith (0.001), miller (0.001) | [MASK] (10.462), they (10.533), she (10.550), replace (10.559), friendly (10.563) |
| Inv-Unigram | . (0.107), the (0.033), , (0.018), and (0.012), of (0.010) | [MASK] (0.654), [SEP] (1.565), [CLS] (1.680), 禾 (1.712), ャ (1.714) |
| Inv-Simplex | he (0.871), they (0.012), she (0.010), australia (0.001), taylor (0.001) | [MASK] (0.694), [SEP] (1.031), ##´ (1.051), 禾 (1.054), ය (1.056) |

## NRB Raw-error example: gold=LOC, Raw=PER

**Cunningham** is an unincorporated community in Chariton County , in the U.S. state of Missouri .

Pool index 3779; focal input position 1.

| Arm | Top5 MLM predictions at focal column | Nearest5 word embeddings |
|---|---|---|
| Raw | . (0.091), cunningham (0.034), the (0.017), , (0.012), north (0.006) | cunningham (0.000), 1905 (1.127), 1901 (1.130), 1902 (1.132), 1907 (1.139) |
| MASK | midway (0.007), washington (0.006), liberty (0.004), union (0.003), troy (0.003) | [MASK] (0.000), [SEP] (1.463), [CLS] (1.545), ##´ (1.621), ##\ (1.629) |
| Inv-MaskPrior | midway (0.006), washington (0.005), liberty (0.005), union (0.004), hope (0.003) | [MASK] (10.209), property (10.295), and (10.297), [SEP] (10.298), ##on (10.309) |
| Inv-Unigram | . (0.064), the (0.038), in (0.034), - (0.030), and (0.023) | [MASK] (0.796), [SEP] (1.660), ##\ (1.748), [CLS] (1.752), ##´ (1.754) |
| Inv-Simplex | midway (0.007), washington (0.006), liberty (0.004), union (0.003), troy (0.003) | [MASK] (0.033), [SEP] (1.437), [CLS] (1.541), ##´ (1.592), ##\ (1.600) |
