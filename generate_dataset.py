#!/usr/bin/env python3
"""Build synthetic Romanized-Nepali -> Devanagari training data for mlx_lm.

Sources
  1. A curated seed set of conversational / slang Nepali sentences (below).
  2. A lexicon of 300+ words with the spellings people actually type
     (particles, pronouns, slang, contractions, English loanwords).
  3. Optionally, clean Nepali sentences streamed from Hugging Face
     (default: wikimedia/wikipedia, config 20231101.ne).

Every Devanagari sentence is turned into Romanized input by a *noisy*
reverse transliterator. Each sentence gets a randomly sampled "typing style"
(chh vs ch vs x, aa vs a, s vs sh, schwa keeping, punctuation habits...) so
the model sees the real spread of how Nepali is typed in Latin script.

Output: data/train.jsonl and data/valid.jsonl in mlx_lm chat format.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from common import build_messages, normalize_devanagari, normalize_roman

try:  # Baseline romaniser used for a slice of the corpus.
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate as _sanscript_transliterate
except ImportError:  # pragma: no cover - listed in requirements.txt
    sanscript = None
    _sanscript_transliterate = None


# ---------------------------------------------------------------------------
# 1. Curated conversational seed sentences (one per line).
# ---------------------------------------------------------------------------
SEED_TEXT = """
ओए भाइ, के गर्दै?
भात खाइस् त?
के रे, अस्ति मैले तँलाई सय रुपैयाँ दिनुथियो।
म तँलाई अहिले ई-सेवा हान्दिन्छु है त...
ल त मोज गर।
यसो बस्नुपर्ने बाह्रसिङ्गे सहित कहिले हो त?
के छ खबर?
सन्चै छ, तँलाई नि?
कता हिँडिस्?
घर पुगिस् कि नाइँ?
आज के प्लान छ?
बेलुका भेटौँ न।
म अफिसमा छु, पछि फोन गर्छु।
मोबाइलमा ब्यालेन्स छैन यार।
बाइक लिएर आइज न।
हिजो राति कहाँ थिइस्?
खाना खायौ?
के खायौ आज?
दाइ, एकछिन पर्खिनु न।
ठिक छ, म आउँदैछु।
कति बजे आउँछस्?
अलि ढिलो हुन्छ होला।
ट्राफिक जाम छ यहाँ।
यार, आज त साह्रै गर्मी छ।
पानी पर्ला जस्तो छ।
छाता बोकेर आउनु है।
के गर्ने होला अब?
थाहा छैन यार।
मलाई त केही थाहा छैन।
उसले के भन्यो?
ऊ त आउँदिन रे।
किन नआउने रे?
उसको बाइक बिग्रियो रे।
ल ठिक छ, पछि कुरा गरौँला।
हुन्छ, बाई।
धन्यवाद है दाइ।
केही छैन, सधैँ स्वागत छ।
माफ गर्नुहोला, ढिलो भयो।
तिमी कहाँ हौ?
तिमीहरू कता हौ अहिले?
यो मेरो साथी हो।
हो र? मलाई त थाहै थिएन।
हो नि, साँच्चै भनेको।
होइन होला, झुट बोलिस् तैँले।
के हो यो?
यो के हो?
त्यो को हो?
को आयो?
कसले भन्यो?
म भोलि काठमाडौँ जाँदैछु।
पोखरा घुम्न जाने हो?
कहिले फर्किन्छौ?
अर्को हप्ता फर्किन्छु होला।
खर्च कति लाग्यो?
पाँच सय रुपैयाँ लाग्यो।
एक सय रुपैयाँ दे न।
मसँग पैसा छैन।
पछि दिन्छु नि।
खल्तीमा पठाइदिन्छु।
ई-सेवा नम्बर पठा त।
मेरो नम्बर सेभ गर।
मलाई मेसेज गर्नु है।
फेसबुकमा मेसेज गरेको थिएँ, देखिनस्?
नेट छैन यार, डाटा सकियो।
वाइफाइको पासवर्ड के हो?
चार्जर छ तँसँग?
फोनको ब्याट्री सकियो।
लौ न, फेरि बिर्सिएँ।
के भो र?
केही भएन, यत्तिकै।
बोर भइरहेको छ।
चिया खान जाऊँ न।
मोमो खाने कि चाउमिन?
मलाई त मोमो नै चाहियो।
बिल कसले तिर्ने?
आज म तिर्छु।
अर्को पल्ट तँ तिर्नु पर्छ है।
ल ल, हुन्छ।
पख न, एकछिन।
आइज, छिटो।
कहाँ पुगिस्?
नजिकै छु, पाँच मिनेटमा पुग्छु।
झुट नबोल।
साँच्चै हो।
कसम।
पागल हो र तँ?
के बकबक गरिरहेको?
चुप लाग्।
एकदमै राम्रो भयो।
कस्तो राम्रो!
जाबो कुरामा किन रिसाउँछस्?
रिस नगर न।
सरी है।
ठिकै छ, केही छैन।
परीक्षा कस्तो भयो?
राम्रै भयो जस्तो लाग्छ।
रिजल्ट कहिले आउँछ?
पढ्न मन लाग्दैन।
भोलि कलेज जाने हो?
क्लास कति बजे छ?
सरले होमवर्क दिनुभयो।
नोट्स पठाइदे न।
काम कस्तो चल्दैछ?
ठिकै छ, चलिरहेको छ।
बोसले फेरि गाली गर्यो।
तलब कहिले आउँछ?
छुट्टी लिएर घर जान्छु।
आमालाई सन्चो छैन।
अस्पताल लैजानु पर्छ कि?
डाक्टरले औषधि दिनुभयो।
अब ठिक हुन्छ होला।
घरमा सबैलाई सम्झना छ।
बुवा के गर्दै हुनुहुन्छ?
दिदीको बिहे कहिले हो?
माघमा हो रे।
निम्तो आएको छ?
पक्का आउनु है।
नाच्नु पर्छ नि त्यो दिन।
गीत बजा न।
यो गीत त कडा छ।
भिडियो हेरिस्?
युट्युबमा छ।
लिंक पठा न।
नेपालीमा लेख न।
के लेखेको बुझिनँ।
फेरि भन त।
बिस्तारै बोल न।
म बुझ्दिनँ यस्तो कुरा।
उसले मलाई धोका दियो।
माया गर्छु भनेको थियो।
छोडिदे यार, बिर्सिदे।
अर्को पाइहालिन्छ नि।
मन दुख्यो।
चिन्ता नगर, सब ठिक हुन्छ।
म छु नि तँसँग।
भाइ, एउटा कुरा भन्छु।
रिसाउँदैनस् भने भन्छु।
भन न के हो?
मैले उसलाई साया किनिदिएँ।
रातो साया राम्रो देखिन्छ।
सय जना मान्छे आएका थिए।
दुई सय पचास रुपैयाँ भयो।
टिकट काटिस्?
बसको टिकट महँगो छ।
टाउको दुखेको छ।
टेबलमा राखिदे।
त के गर्ने त?
तँ त पागल रहेछस्।
कहाँ जाने हो?
को को आउँदैछन्?
खाजा खाइसक्यौ?
अझै खाएको छैन।
भोक लाग्यो।
प्यास लाग्यो, पानी दे न।
निद्रा लाग्यो, सुत्छु अब।
शुभ रात्री।
शुभ प्रभात।
बिहान सबेरै उठ्नु पर्छ।
अलार्म लगाइदे।
गाडी कहाँ पार्क गरिस्?
पेट्रोल सकियो।
पम्पमा लाइन लामो छ।
ट्याक्सी बोलाऊँ कि?
पठाओ बोला न।
भाडा कति भयो?
तीन सय मागे।
धेरै भयो, दुई सयमा जाने कि?
ठिक छ, हिँड।
सामान बोक्न सघाइदे।
यो झोला गह्रौँ छ।
पसलमा दूध किन्न जा।
चामल सकिएछ।
तरकारी के पकाउने?
आलु र काउली।
मासु खाने मन छ।
आज खसीको मासु पकाउँ।
दसैँमा घर जाने हो?
तिहारमा देउसी खेल्ने।
टीका लगाउन आउनु।
रमाइलो गरौँ।
फुटबल खेल्न जाने?
म्याच कति बजे हो?
नेपाल जित्यो!
हारे यार, दुःख लाग्यो।
खेल हेर्न मजा आयो।
मौसम राम्रो छ आज।
हिउँ परेको छ रे।
जाडो भयो, ज्याकेट लगा।
कपडा धोइदे न।
कोठा सफा गर।
कत्ति फोहोर गरेको!
म थाकेँ यार।
एकछिन आराम गर्छु।
फुर्सद छ भने आइज।
मलाई फुर्सद छैन आज।
भोलि भेटौँला।
के छ हालखबर?
लामो समयपछि भेट भयो।
कस्तो दुब्लाएको!
मोटाएछस् त।
कपाल काटिस्?
नयाँ लुगा किनिस्?
कति पर्यो?
सस्तो रहेछ।
मलाई पनि एउटा ल्याइदे।
अनलाइनबाट मगाएको।
डेलिभरी आयो?
अझै आएको छैन।
कल गर्छु है।
फोन उठाइनस् त?
बिजी थिएँ।
मिटिङमा थिएँ।
ल्यापटप बिग्रियो।
कम्प्युटर चल्दैन।
एप डाउनलोड गर।
पासवर्ड बिर्सिएँ।
फोटो खिच न।
राम्रो आयो फोटो।
इन्स्टामा हाल्छु।
टिकटक बनाऔँ।
कस्तो लाज लाग्यो।
के बिग्रिन्छ र?
हुँदैन, म जान्नँ।
जानै पर्छ।
किन नजाने?
मन छैन।
जे होस्, जान्छु।
सबै ठिक छ नि?
तिम्रो घरमा सबैलाई कस्तो छ?
उहाँ घरमा हुनुहुन्छ?
हजुर, म बोल्दैछु।
हजुर, के भन्नुभयो?
नमस्ते दाइ, सन्चै हुनुहुन्छ?
तपाईंलाई कस्तो छ?
म त ठिकै छु।
आमा, भात पाक्यो?
भाइ स्कुल गयो।
बहिनीले के भनी?
तिमीहरू कहिले आउँछौ?
हामी त भोलि बिहानै निस्कन्छौँ।
के गर्दैछौ तिमीहरू?
कुरा गर्दै थियौँ।
ओइ, सुन त।
हेर न, कस्तो भयो।
जा जा, केही हुँदैन।
पैसा पठाइस् कि नाइँ?
अहिले नै पठाउँछु।
खल्ती कि ई-सेवा?
जे भए नि हुन्छ।
बैंकमा जानु पर्छ।
एटीएम कहाँ छ?
सय रुपैयाँको नोट छ?
खुद्रा छैन।
कति हो यसको?
अलि सस्तो गर्नु न दाइ।
अन्तिम कति?
ल ठिक छ, दिनुस्।
मैले अस्ति नै भनेको थिएँ।
मैले तँलाई बिर्सेको छैन।
बुझिस्? म तँलाई छोड्दिन।
पख्, म आउँदैछु।
पख् मुजी, के गरिस् तैँले?
आची खाको कुरा नगर।
के आची कुरा गर्छस्?
साला, फेरि ढिलो गरिस्।
मुजी, फोन किन उठाइनस्?
हेर्, म भन्छु तँलाई।
थाहा छ? म त भोलि जान्छु।
किन? म त गइसकेँ।
सुन्, म अहिले बिजी छु।
ठिक छ? म पछि फोन गर्छु।
देखिस्? म त पहिले नै भनेको थिएँ।
बुझ्यौ? म फेरि भन्दिनँ।
हो, म पनि आउँछु।
होइन, म जान्नँ।
अनि म के गरूँ त?
अब म के भनूँ?
म त हाँसेर मरेँ।
म त छक्क परेँ।
तँ त लाटो रहेछस्।
गधा जस्तो कुरा नगर्।
बेकार कुरा नगर यार।
बकवास बन्द गर्।
दिमाग खराब नगर्।
टाउको नखा।
धेरै नबोल्।
चुप लाग् मुजी।
ए साला, कता हराइस्?
कति ढिलो गरेको, आइज छिटो।
मलाई थाहा थियो तँ यस्तै गर्छस्।
तैँले मलाई धोका दिइस्।
अब म तँसँग बोल्दिनँ।
ल जा, तेरो मर्जी।
जे गर्नु छ गर्।
मलाई केही मतलब छैन।
भाउ नखा धेरै।
हावा नफाल्।
फुर्ती नलगा।
चिल गर् यार।
टेन्सन नले।
सेटिङ मिलाइदिन्छु।
पार्टी कहिले दिन्छस्?
आज त पार्टी हो।
दाइ, एक प्लेट मोमो।
भोक लागेर मरेँ।
थकाइ लाग्यो, घर जान्छु।
घर पुगेर मेसेज गर्छु।
भोलि अफिस छैन रे।
बोसले छुट्टी दियो।
सरले आज क्लास लिनुभएन।
परीक्षा सकियो, अब मोज।
रिजल्ट आयो, पास भइस्?
जाँच कस्तो दियौ?
काम सकेर आउँछु।
पैसा फिर्ता कहिले दिन्छस्?
अस्ति लिएको पैसा खोई?
भोलि पक्का दिन्छु, कसम।
ई-सेवा गरिदिन्छु।
रिचार्ज गरिदे न।
भिडियो कल गर्।
कल उठा न।
किन रिप्लाई गर्दैनस्?
सिन गरेर पनि रिप्लाई गरेन।
ब्लक गरिदिन्छु है।
स्टोरी हेरिस्?
ग्रुपमा मेसेज गर्।
तिमीहरू को को हौ?
तिमीहरू ठिक छौ?
तिमीहरू कहिले आउने हौ?
तपाईंहरू कहाँ हुनुहुन्छ?
हामी आउँदैछौँ।
उनीहरू आइसके।
ऊ आयो कि आएन?
दिदीले भात पकाउनुभयो।
आमाले बोलाउनुभयो।
बुवा रिसाउनुहुन्छ।
म तँलाई अस्ति नै भनेको थिएँ नि।
तँलाई के भो?
तँलाई थाहा छैन?
म तँलाई पछि भन्छु।
मैले खाइसकेँ, तैँले खाइस्?
मैले भनेको मान्।
"""

# ---------------------------------------------------------------------------
# 2. Lexicon: Devanagari word | how people actually type it (first = most common).
# ---------------------------------------------------------------------------
LEXICON_TEXT = """
ओए | oe, oye, oy
ओइ | oi, oii, oe
भाइ | bhai, vai, bhaai
के | k, ke, kay
को | ko
कसले | kasle, kasley
गर्दै | gardai, gardae, gardei
भात | bhat, bhaat
खाइस् | khais, khaais, khais
त | ta, t, taa
रे | re, ray
अस्ति | asti
मैले | maile, maile, mle
तँलाई | talai, talaai, tlai, tanlai
तँ | ta, tan, taa
तँसँग | tasanga, tasang, tansanga
तैँले | taile, tainle
सय | saya, sai, saye
साया | saya, saaya
रुपैयाँ | rupya, rupaiya, rupiya, rupaiyan, rupaiyaa
दिनुथियो | dinuthyo, dinuthiyo, dinu thiyo
म | ma, m
अहिले | aile, ahile, ahle, aaile
ई-सेवा | esewa, e-sewa, esewa, isewa
हान्दिन्छु | handinchu, handinchhu, handinxu, haandinchu
है | hai, hae, hy
ल | la, l, laa
मोज | moj, moz, mauj
गर | gar, gara
यसो | eso, yeso, esso, yesso
बस्नुपर्ने | basnu parni, basnuparne, basnu parne, basnuparni
बाह्रसिङ्गे | barasinghe, bahrasinghe, barhasinge, barasinge
सहित | sahit, sahita
कहिले | kaile, kahile, kahle, kailey
हो | ho
हौ | ho, hau, hou
छ | cha, chha, xa, 6
छैन | chaina, chhaina, xaina, chhain
छु | chu, chhu, xu
छस् | chas, chhas, xas
छौ | chau, chhau, xau, cho
छन् | chan, chhan, xan
हुन्छ | huncha, hunchha, hunxa, hunx
गर्छु | garchu, garchhu, garxu
गर्छ | garcha, garchha, garxa
नि | ni, nee
पो | po
हगि | hagi, hagee
यार | yaar, yar
दाइ | dai, daai, dye
दिदी | didi, dd
बहिनी | bahini, baini
आमा | aama, ama
बुवा | buwa, buba, bua
साथी | sathi, saathi
खबर | khabar, khabr
सन्चै | sanchai, sanchei, sanchae
सन्चो | sancho, sanchoo
कता | kata, kta
कहाँ | kaha, kahan, kaa, kahaa
किन | kina, kin
कसरी | kasari
कति | kati, kti
कस्तो | kasto
यस्तो | yesto, esto
त्यस्तो | tyesto, testo
त्यो | tyo, teo
यो | yo, eo
ऊ | u, uu
उसले | usle
उसको | usko
उसलाई | uslai, uslaai
तिमी | timi
तिमीहरू | timiharu, timiru, timeharu
हामी | hami, haami
तपाईं | tapai, tapain, tapaai
तपाईंलाई | tapailai, tapainlai
उहाँ | uha, uhaa, uhan
हजुर | hajur, hajoor
नमस्ते | namaste, namastey
धन्यवाद | dhanyabad, dhanyawad, dhanyabaad
ठिक | thik, theek, thikk
ठिकै | thikai, thikae
अनि | ani
अब | aba, ab
अझै | ajhai, ajhae, ajai
पनि | pani
नै | nai
नाइँ | nai, naai, nain
होइन | hoina, hoena, hoeina
हुँदैन | hudaina, hundaina, hudaena
भो | bho, vo
भयो | bhayo, vayo, bhaeo
भएन | bhaena, vayena, bhayena
थियो | thiyo, thyo
थिएँ | thiye, thie, thiyen
थिएन | thiena, thiyena
थिइस् | thiis, thiyis
जस्तो | jasto
होला | hola
रहेछ | raichha, rahechha, raicha, rahecha
रहेछस् | raichhas, rahechhas, raichas
लौ | lau, lou
बाई | bye, bai
सरी | sorry, sori
प्लान | plan
मोबाइल | mobile, mobail
मोबाइलमा | mobile ma, mobilema, mobailma
बाइक | bike, baik
अफिस | office, afis, offic
अफिसमा | office ma, officema, afisma
फोन | phone, fon, phon
मेसेज | message, msg, mesej
ब्यालेन्स | balance, byalens
नेट | net
डाटा | data, daata
वाइफाइ | wifi, waifai
पासवर्ड | password, pasword
चार्जर | charger, charjar
ब्याट्री | battery, byatri
फेसबुक | facebook, fb
इन्स्टा | insta
टिकटक | tiktok
युट्युब | youtube, yt
लिंक | link
भिडियो | video, bhidiyo
फोटो | photo, foto
ल्यापटप | laptop
कम्प्युटर | computer, kampyutar
एप | app
डाउनलोड | download
अनलाइन | online
डेलिभरी | delivery
मिटिङ | meeting
बिजी | busy, bizi, biji
बोर | bore, bor
बोस | boss
कलेज | college, kalej
क्लास | class
होमवर्क | homework
नोट्स | notes
स्कुल | school, skul
सर | sir, sar
टिकट | ticket, tikat, tikkat
बस | bus, bas
ट्याक्सी | taxi
पठाओ | pathao
ट्राफिक | traffic
जाम | jam
पार्क | park
पेट्रोल | petrol
पम्प | pump
लाइन | line
म्याच | match
फुटबल | football, futbal
ज्याकेट | jacket
टेबल | table, tebal
डाक्टर | doctor, daktar
अस्पताल | aspatal, aspataal
रिजल्ट | result
मिनेट | minute, minet
अलार्म | alarm
खल्ती | khalti
बैंक | bank
एटीएम | atm
नम्बर | number, nambar
सेभ | save
कल | call
मोमो | momo
चाउमिन | chowmein, chaumin
चिया | chiya, chia
बिल | bill
गाडी | gadi, gaadi
झोला | jhola
दूध | dudh
चामल | chamal
तरकारी | tarkari
आलु | aalu, alu
काउली | kauli
मासु | masu
खसी | khasi
दसैँ | dashain, dasain
तिहार | tihar
देउसी | deusi
टीका | tika
बिहे | bihe, biya, bihey
माघ | magh
साँच्चै | sachhai, sachai, sacchai, saachhai
कसम | kasam
पागल | pagal
झुट | jhut, jhuth
चुप | chup
लाग् | lag
रिस | ris
फुर्सद | fursad, fursat
हालखबर | halkhabar
दुब्लाएको | dublayeko, dublaeko
मोटाएछस् | motaechhas, motaichas, motayechhas
भेटौँ | bhetau, bhetaun, bhetaw
भेटौँला | bhetaula, bhetaunla
गरौँला | garaula, garaunla
गरौँ | garau, garaun, garaw
जाऊँ | jau, jaun, jaau
आइज | aaija, aija, aaij, aij
पख | pakha, pakh
एकछिन | ekchin, ekchhin, ekxin
छिटो | chito, chhito, xito
बिस्तारै | bistarai, bistarae
साह्रै | sahrai, sarai, sahrae
एकदमै | ekdamai, ekdam
धेरै | dherai, dherae
अलि | ali
केही | kehi, kei
सबै | sabai, sabae
सब | sab
जे | je
होस् | hos
सधैँ | sadhai, sadhain
लाग्यो | lagyo, laagyo
पर्छ | parcha, parchha, parxa
पर्यो | paryo
पर्ला | parla
गयो | gayo, geyo
आयो | aayo, ayo
आउँछ | aaucha, aauchha, aucha, aunxa
आउँछस् | aauchas, auchas, aauchhas, auxas
आउँछौ | aauchau, auchau, auxau
आउँदैछु | aaudaichu, audaichu, aaudai chu, audaixu
आउँदैछन् | aaudaichan, audaichan, audaixan
आउनु | aaunu, aunu
आउँदिन | aaudina, audina, aundina
जाने | jane, jaane, jani
जान्छु | janchu, jaanchhu, janxu
जाँदैछु | jadaichu, jandaichhu, jadaixu
गर्ने | garne, garni
खाने | khane, khani, khaane
भन्छु | bhanchu, bhanchhu, vanchu, bhanxu
भन्यो | bhanyo, vanyo
भनेको | bhaneko, vaneko
भन | bhana, bhan, vana
भन्नुभयो | bhannubhayo, vannuvayo
बुझिनँ | bujhina, bujhinan, bujina
बुझ्दिनँ | bujhdina, bujhdinan
थाहा | thaha, thaa, tha
थाहै | thahai, thaai
चाहियो | chahiyo, chaiyo
मन | man
लाग्छ | lagcha, lagchha, lagxa
दे | de
दिन्छु | dinchu, dinchhu, dinxu
लेख | lekh, lekha
न | na, n
र | ra, r
कि | ki
भने | bhane, vane
अर्को | arko
पल्ट | palta, palat
भोलि | bholi, voli
हिजो | hijo
आज | aaja, aaj, aja, aj
राति | rati, raati
बेलुका | beluka, belukha
बिहान | bihana, bihan
बिहानै | bihanai, bihanae
सबेरै | saberai
पछि | pachi, pachhi, paxi
नजिकै | najikai, najik
यहाँ | yaha, yahan, yaa
त्यहाँ | tyaha, tyahan
काठमाडौँ | kathmandu, ktm, kathmadau
पोखरा | pokhara
नेपाल | nepal
नेपाली | nepali
राम्रो | ramro, raamro
राम्रै | ramrai
रमाइलो | ramailo, rmailo
कडा | kada, kadaa
मजा | maja, majja, mazza
जाबो | jabo
बकबक | bakbak
गाली | gali
तलब | talab
छुट्टी | chutti, chhutti, xutti
सम्झना | samjhana
पक्का | pakka
निम्तो | nimto
चिन्ता | chinta
धोका | dhoka
माया | maya
लाज | laaj, laj
मान्छे | manchhe, manche, manxe
जना | jana
दुई | dui
तीन | tin, teen
चार | char
पाँच | pach, panch, paanch
एक | ek
एउटा | euta, eutaa, yeuta
पचास | pachas
रातो | rato
टाउको | tauko, taauko
खुद्रा | khudra
अन्तिम | antim
दिनुस् | dinus, dinu
जा | ja, jaa
खाना | khana, khaana
खायौ | khayau, khayo, khaau
पैसा | paisa, paisaa
पठा | patha, pathaa
पठाइस् | pathais, pathaais
पठाउँछु | pathauchu, pathaunchu, pathauxu
पठाइदिन्छु | pathaidinchu, pathaidinxu, pathaedinchu
हान्दे | hande, handey
हानेर | hanera, haanera
गर्नु | garnu
पर्ने | parne, parni
सक्छु | sakchu, sakxu
सकियो | sakiyo
भनी | bhani, vani
भन्दै | bhandai, vandai
हुनुहुन्छ | hunuhuncha, hunuhunchha, hunuhunxa
दिनुभयो | dinubhayo, dinuvayo
छोड्दिन | choddina, chhoddina, chodina, xoddina, chhodina
बुझिस् | bujhis, bujhes, bujhiss
बुझ्यौ | bujhyau, bujhyo, bujhau
आची | achi, aachi
मुजी | muji, mujii, mugi
साला | sala, saala
खाको | khako, khaako
बिर्सेको | birseko, birsheko
पख् | pakh, pakha
हेर् | her, hera
सुन् | sun, suna
गर् | gar, gara
बोल्दिनँ | boldina, boldinna
भन्दिनँ | bhandina, vandina
जान्नँ | janna, jaanna, jandina
मतलब | matlab
टेन्सन | tension
चिल | chill
सेटिङ | setting
पार्टी | party
रिचार्ज | recharge
रिप्लाई | reply
ब्लक | block
स्टोरी | story
ग्रुप | group
फुर्ती | phurti, furti
भाउ | bhau
लाटो | lato, laato
गधा | gadha
बकवास | bakwas, bakwaas
दिमाग | dimag, dimaag
उनीहरू | uniharu
तपाईंहरू | tapaiharu, tapainharu
आइसके | aaisake, aisake
भइस् | bhais, vais
दिइस् | diis, diyis
गरिस् | garis
गरूँ | garu, garun
भनूँ | bhanu, bhanun
मर्जी | marji, marzi
खोई | khoi, khoe
तेरो | tero
देखिस् | dekhis
"""

# Common postpositions / clitics attached to nouns and pronouns.
SUFFIXES = {
    "लाई": ["lai", "laai"],
    "ले": ["le"],
    "को": ["ko"],
    "का": ["ka"],
    "की": ["ki"],
    "मा": ["ma"],
    "बाट": ["bata", "bat"],
    "सँग": ["sanga", "sang", "sangai"],
    "हरू": ["haru", "ru"],
    "हरूलाई": ["harulai"],
    "हरूको": ["haruko"],
    "नै": ["nai"],
    "पनि": ["pani"],
    "पछि": ["pachi", "pachhi", "paxi"],
    "भन्दा": ["bhanda", "vanda"],
    "तिर": ["tira", "tir"],
}


def _parse_seeds(text: str) -> list[str]:
    seen, out = set(), []
    for line in text.strip().splitlines():
        s = normalize_devanagari(line)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _parse_lexicon(text: str) -> dict[str, list[str]]:
    lex: dict[str, list[str]] = {}
    for line in text.strip().splitlines():
        if "|" not in line:
            continue
        dev, roms = line.split("|", 1)
        dev = normalize_devanagari(dev)
        variants = []
        for r in roms.split(","):
            r = r.strip().lower()
            if r and r not in variants:
                variants.append(r)
        if dev and variants:
            lex.setdefault(dev, [])
            for v in variants:
                if v not in lex[dev]:
                    lex[dev].append(v)
    return lex


SEEDS = _parse_seeds(SEED_TEXT)
LEXICON = _parse_lexicon(LEXICON_TEXT)
# Real-world spellings from AI4Bharat Aksharantar (filled in main(); curated LEXICON wins).
AKSH_SPELLINGS: dict[str, list[str]] = {}
# Particles people glue onto the previous word ("astinai", "aileta").
GLUE_PARTICLES = {"नै", "त", "नि", "पो", "रे", "है"}


# ---------------------------------------------------------------------------
# 3. Noisy reverse transliterator (Devanagari -> casual Roman Nepali).
# ---------------------------------------------------------------------------
VIRAMA = "्"
NUKTA = "़"
ANUSVARA = "ं"
CHANDRABINDU = "ँ"
VISARGA = "ः"
JOINERS = {"‌", "‍"}
MODIFIERS = {ANUSVARA, CHANDRABINDU, VISARGA}

CONSONANTS = set("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह")
NUKTA_CONSONANTS = {"क़": "क", "ख़": "ख", "ग़": "ग", "ज़": "ज",
                    "ड़": "ड", "ढ़": "ढ", "फ़": "फ", "य़": "य"}
MATRAS = set("ािीुूृेैोौॅॉ")
INDEPENDENT_VOWELS = set("अआइईउऊऋएऐओऔऑ")
DEV_DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}
LABIALS = set("पफबभम")

FIXED_CONSONANT = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "च": "ch", "ज": "j", "झ": "jh",
    "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t",
    "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "ब": "b", "म": "m",
    "य": "y", "र": "r", "ल": "l", "स": "s", "ह": "h",
}

DEV_PUNCT_RE = re.compile(r"^(.*?)([।॥?!,.;:]*)$")
QUOTES = "\"'“”‘’()[]{}"


@dataclass
class Style:
    """Per-sentence typing habits, so variation is consistent within a message."""
    chh: str              # how छ is typed: ch / chh / x
    p_aa: float           # ा -> "aa" rather than "a"
    p_ee: float           # ी -> "ee"
    p_oo: float           # ू -> "oo"
    p_s: float            # श/ष -> "s" rather than "sh"
    p_f: float            # फ -> "f" rather than "ph"
    w: str                # व -> w / b / v
    p_bh_v: float         # भ -> "v" (vai, vayo)
    p_final_a: float      # keep a word-final inherent schwa
    p_medial_drop: float  # apply medial schwa deletion (VC_CV) when it fits
    p_lex_first: float    # pick the most common lexicon spelling
    p_punct: float        # keep sentence punctuation
    p_chandra_n: float    # ँ -> "n"
    p_suffix_space: float # "ghar ma" vs "gharma"
    p_itrans: float       # use indic-transliteration ITRANS baseline for a word

    @classmethod
    def sample(cls, rng: random.Random) -> "Style":
        return cls(
            chh=rng.choices(["ch", "chh", "x"], weights=[0.45, 0.33, 0.22])[0],
            p_aa=rng.uniform(0.02, 0.45),
            p_ee=rng.uniform(0.0, 0.3),
            p_oo=rng.uniform(0.0, 0.25),
            p_s=rng.uniform(0.3, 0.85),
            p_f=rng.uniform(0.2, 0.85),
            w=rng.choices(["w", "b", "v"], weights=[0.6, 0.2, 0.2])[0],
            p_bh_v=rng.choice([0.0, 0.0, 0.0, 0.15, 0.6]),
            p_final_a=rng.uniform(0.0, 0.15),
            p_medial_drop=rng.uniform(0.55, 0.95),
            p_lex_first=rng.uniform(0.35, 0.85),
            p_punct=rng.choice([0.0, 0.1, 0.3, 0.6, 0.9]),
            p_chandra_n=rng.uniform(0.1, 0.6),
            p_suffix_space=rng.uniform(0.05, 0.5),
            p_itrans=rng.choice([0.0, 0.0, 0.0, 0.0, 0.15]),
        )


@dataclass
class Akshara:
    consonants: list[str]
    vowel: str | None      # matra, independent vowel, VIRAMA, or None (inherent a)
    modifiers: list[str]


def parse_aksharas(word: str) -> list[Akshara | str]:
    """Split a Devanagari word into syllable units; non-letters are kept as str."""
    out: list[Akshara | str] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        if ch in JOINERS or ch == NUKTA:
            i += 1
            continue
        if ch in NUKTA_CONSONANTS:
            ch = NUKTA_CONSONANTS[ch]
        if ch in CONSONANTS:
            cluster = [ch]
            vowel = None
            i += 1
            while i < n and word[i] in JOINERS | {NUKTA}:
                i += 1
            while i < n and word[i] == VIRAMA:
                j = i + 1
                while j < n and word[j] in JOINERS:
                    j += 1
                nxt = NUKTA_CONSONANTS.get(word[j], word[j]) if j < n else ""
                if nxt in CONSONANTS:
                    cluster.append(nxt)
                    i = j + 1
                    while i < n and word[i] in JOINERS | {NUKTA}:
                        i += 1
                else:
                    vowel = VIRAMA
                    i = j
                    break
            if vowel is None and i < n and word[i] in MATRAS:
                vowel = word[i]
                i += 1
            mods = []
            while i < n and word[i] in MODIFIERS:
                mods.append(word[i])
                i += 1
            out.append(Akshara(cluster, vowel, mods))
        elif ch in INDEPENDENT_VOWELS:
            i += 1
            mods = []
            while i < n and word[i] in MODIFIERS:
                mods.append(word[i])
                i += 1
            out.append(Akshara([], ch, mods))
        elif ch in DEV_DIGITS:
            out.append(DEV_DIGITS[ch])
            i += 1
        elif ch in MODIFIERS or ch in MATRAS or ch == VIRAMA:
            i += 1  # stray mark, ignore
        else:
            out.append(ch)
            i += 1
    return out


def itrans_casual(word: str, rng: random.Random) -> str | None:
    """Baseline romanisation via indic-transliteration, flattened to casual typing."""
    if _sanscript_transliterate is None:
        return None
    try:
        t = _sanscript_transliterate(word, sanscript.DEVANAGARI, sanscript.ITRANS)
    except Exception:
        return None
    for a, b in (("RRi", "ri"), ("RRI", "ri"), ("~N", "ng"), ("~n", "n"), (".N", "n"),
                 (".n", "n"), (".h", ""), (".a", ""), ("GY", "gy"), ("Ch", "chh"),
                 ("A", "aa"), ("I", "ee"), ("U", "oo"), ("M", "n"), ("H", "h"),
                 ("Sh", "sh"), ("x", "ksh"), ("^", "")):
        t = t.replace(a, b)
    t = re.sub(r"[^a-z\-]", "", t.lower())
    # ITRANS keeps every inherent schwa; Nepali speakers drop the final one.
    if len(t) > 2 and t.endswith("a") and t[-2] not in "aeiou" and rng.random() < 0.85:
        t = t[:-1]
    return t or None


class NoisyRomanizer:
    def __init__(self, rng: random.Random, style: Style | None = None):
        self.rng = rng
        self.style = style or Style.sample(rng)

    # -- low-level pieces -------------------------------------------------
    def _consonant(self, c: str) -> str:
        r, s = self.rng.random, self.style
        if c == "छ":
            return s.chh if r() < 0.85 else r_choice(self.rng, ["ch", "chh", "x"])
        if c == "फ":
            return "f" if r() < s.p_f else "ph"
        if c in ("श", "ष"):
            return "s" if r() < s.p_s else "sh"
        if c == "व":
            return s.w if r() < 0.85 else "w"
        if c == "भ":
            return "v" if r() < s.p_bh_v else "bh"
        if c == "ङ":
            return "ng" if r() < 0.7 else "n"
        return FIXED_CONSONANT[c]

    def _cluster(self, cluster: list[str]) -> str:
        if cluster == ["क", "ष"]:
            return r_choice(self.rng, ["chh", "ksh", "x", "chh"])
        if cluster == ["ज", "ञ"]:
            return "gy"
        if cluster == ["छ", "छ"] or cluster == ["च", "छ"]:
            return r_choice(self.rng, ["chh", "cch", "chh"])
        return "".join(self._consonant(c) for c in cluster)

    def _vowel(self, v: str, word_initial: bool) -> str:
        r, s = self.rng.random, self.style
        if v in ("ा", "आ"):
            return "aa" if r() < s.p_aa else "a"
        if v in ("ि", "इ"):
            return "i"
        if v in ("ी", "ई"):
            return "ee" if r() < s.p_ee else "i"
        if v in ("ु", "उ"):
            return "u"
        if v in ("ू", "ऊ"):
            return "oo" if r() < s.p_oo else "u"
        if v in ("ृ", "ऋ"):
            return "ri"
        if v in ("े", "ॅ"):
            return "e"
        if v == "ए":
            return "ye" if word_initial and r() < 0.15 else "e"
        if v in ("ै", "ऐ"):
            return r_weighted(self.rng, [("ai", 0.85), ("ae", 0.1), ("ei", 0.05)])
        if v in ("ो", "ओ", "ॉ", "ऑ"):
            return "o"
        if v in ("ौ", "औ"):
            return r_weighted(self.rng, [("au", 0.6), ("ou", 0.3), ("o", 0.1)])
        if v == "अ":
            return "a"
        return ""

    # -- words ------------------------------------------------------------
    def rule_word(self, word: str) -> str:
        units = parse_aksharas(word)
        syllables = [u for u in units if isinstance(u, Akshara)]
        n_syl = len(syllables)
        out: list[str] = []
        syl_idx = -1
        prev_has_vowel = False  # did the previous syllable end in a pronounced vowel?
        for k, unit in enumerate(units):
            if isinstance(unit, str):
                out.append(unit if unit.isascii() and (unit.isalnum() or unit == "-") else "")
                continue
            syl_idx += 1
            is_first = syl_idx == 0
            is_last = syl_idx == n_syl - 1
            piece = self._cluster(unit.consonants) if unit.consonants else ""
            has_vowel = True
            if unit.vowel == VIRAMA:
                has_vowel = False
            elif unit.vowel is None:
                if not unit.consonants:
                    pass
                elif is_last:
                    keep = (
                        n_syl == 1
                        or len(unit.consonants) > 1
                        or bool(unit.modifiers)
                        or self.rng.random() < self.style.p_final_a
                    )
                    if len(unit.consonants) > 1 and self.rng.random() < 0.15:
                        keep = False
                    # -iya endings (क्षेत्रीय, राष्ट्रिय) keep the schwa.
                    if (unit.consonants == ["य"] and n_syl > 1
                            and syllables[syl_idx - 1].vowel in ("ी", "ि")):
                        keep = True
                    if keep:
                        piece += "a"
                    else:
                        has_vowel = False
                else:
                    # Nepali/Hindi schwa syncope, left to right: V C(a) C V -> V C C V
                    # (उनले -> unle, विकासको -> bikasko, प्रधानमन्त्री -> pradhanmantri).
                    nxt = syllables[syl_idx + 1]
                    drop = (
                        not is_first
                        and prev_has_vowel
                        and len(unit.consonants) == 1
                        and not unit.modifiers
                        and len(nxt.consonants) == 1          # never build a CCC cluster
                        and nxt.vowel != VIRAMA
                        # the next schwa must survive (a dropped word-final one doesn't)
                        and (nxt.vowel is not None or syl_idx + 1 < n_syl - 1)
                        and self.rng.random() < self.style.p_medial_drop
                    )
                    if drop:
                        has_vowel = False
                    else:
                        piece += "a"
            else:
                piece += self._vowel(unit.vowel, word_initial=is_first and not unit.consonants)
            for m in unit.modifiers:
                if m == ANUSVARA:
                    nxt = next((u for u in units[k + 1:] if isinstance(u, Akshara)), None)
                    piece += "m" if nxt and nxt.consonants and nxt.consonants[0] in LABIALS else "n"
                elif m == CHANDRABINDU:
                    if self.rng.random() < self.style.p_chandra_n:
                        piece += "n"
                elif m == VISARGA:
                    if self.rng.random() < 0.35:
                        piece += "h"
            prev_has_vowel = has_vowel
            out.append(piece)
        return "".join(out)

    def lexicon_word(self, word: str) -> str:
        variants = LEXICON[word]
        if self.style.chh == "x" and "छ" in word:
            xs = [v for v in variants if "x" in v]
            if xs and self.rng.random() < 0.75:
                return self.rng.choice(xs)
        if self.style.chh == "chh" and "छ" in word:
            chs = [v for v in variants if "chh" in v]
            if chs and self.rng.random() < 0.6:
                return self.rng.choice(chs)
        if len(variants) == 1 or self.rng.random() < self.style.p_lex_first:
            return variants[0]
        return self.rng.choice(variants[1:])

    def word(self, word: str) -> str:
        if not word:
            return ""
        if word in LEXICON:
            return self.lexicon_word(word)
        if word in AKSH_SPELLINGS and self.rng.random() < 0.6:
            return self._styled(self.rng.choice(AKSH_SPELLINGS[word]))
        for suf in sorted(SUFFIXES, key=len, reverse=True):
            if word.endswith(suf) and len(word) > len(suf):
                stem = word[: -len(suf)]
                suffix_rom = self.rng.choice(SUFFIXES[suf])
                if stem in LEXICON:
                    sep = " " if self.rng.random() < self.style.p_suffix_space else ""
                    return self.lexicon_word(stem) + sep + suffix_rom
                if sum(isinstance(u, Akshara) for u in parse_aksharas(stem)) >= 2:
                    # Romanising the stem on its own drops its final schwa the way
                    # speakers do before a postposition (सहरमा -> saharma).
                    sep = " " if self.rng.random() < self.style.p_suffix_space * 0.4 else ""
                    return self.rule_word(stem) + sep + suffix_rom
        if "-" in word:
            parts = [self.word(p) for p in word.split("-")]
            return ("-" if self.rng.random() < 0.4 else "").join(p for p in parts if p)
        if self.style.p_itrans and self.rng.random() < self.style.p_itrans:
            alt = itrans_casual(word, self.rng)
            if alt:
                return alt
        return self.rule_word(word)

    def _styled(self, rom: str) -> str:
        """Bend a standard (Aksharantar) spelling toward this message's typing style."""
        s, r = self.style, self.rng.random
        if "chh" in rom:
            if s.chh == "x" and r() < 0.8:
                rom = rom.replace("chh", "x")
            elif s.chh == "ch" and r() < 0.7:
                rom = rom.replace("chh", "ch")
        if "aa" in rom and r() > s.p_aa:
            rom = rom.replace("aa", "a")
        if "ee" in rom and r() > s.p_ee:
            rom = rom.replace("ee", "i")
        return rom

    # -- sentences --------------------------------------------------------
    def _punct(self, p: str) -> str:
        r, keep = self.rng.random, self.style.p_punct
        if p == "...":
            return "..." if r() < max(keep, 0.5) else r_choice(self.rng, ["..", ""])
        out = []
        for ch in p:
            if ch in "।॥.":
                if r() < keep:
                    out.append("." if r() < 0.7 else "..")
            elif ch == "?":
                if r() < min(1.0, keep + 0.25):
                    out.append("?")
            elif ch == "!":
                if r() < keep:
                    out.append("!")
            elif ch == ",":
                if r() < keep * 0.6:
                    out.append(",")
        return "".join(out)

    def sentence(self, text: str) -> str:
        pieces: list[str] = []
        prev_open = False  # previous word had no punctuation after it
        for chunk in text.split():
            ellipsis = chunk.endswith("...")
            core_chunk = chunk[:-3] if ellipsis else chunk
            m = DEV_PUNCT_RE.match(core_chunk)
            core, trail = (m.group(1), m.group(2)) if m else (core_chunk, "")
            core = core.strip(QUOTES)
            rom = self.word(core)
            punct = self._punct("...") if ellipsis else self._punct(trail)
            token = (rom + punct).strip()
            if token:
                if core in GLUE_PARTICLES and pieces and prev_open and self.rng.random() < 0.12:
                    pieces[-1] += token  # अस्ति नै -> "astinai"
                else:
                    pieces.append(token)
            prev_open = not trail and not ellipsis
        return " ".join(pieces)


def r_choice(rng: random.Random, items: list[str]) -> str:
    return items[rng.randrange(len(items))]


def r_weighted(rng: random.Random, pairs: list[tuple[str, float]]) -> str:
    return rng.choices([p[0] for p in pairs], weights=[p[1] for p in pairs])[0]


# ---------------------------------------------------------------------------
# 4. Optional Hugging Face corpus.
# ---------------------------------------------------------------------------
DEVANAGARI_SENT_RE = re.compile(r"^[ऀ-ॣॱ-ॿ‌‍\s,?!\-]+[।?!]?$")
SENT_SPLIT_RE = re.compile(r"(?<=[।?!])\s+|\n+")
PAREN_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")


def clean_corpus_sentence(raw: str) -> str | None:
    s = PAREN_RE.sub("", raw)
    s = normalize_devanagari(s)
    if not s:
        return None
    if not s.endswith(("।", "?", "!")):
        s += "।"
    if not DEVANAGARI_SENT_RE.match(s):
        return None  # Latin text, digits, odd symbols, etc.
    n_words = len(s.split())
    if not 3 <= n_words <= 16:
        return None
    return s


def fetch_hf_sentences(dataset: str, config: str | None, text_field: str,
                       limit: int, cache_path: Path, refresh: bool) -> list[str]:
    if cache_path.exists() and not refresh:
        sents = [l.strip() for l in cache_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[corpus] reusing {len(sents)} cached sentences from {cache_path}")
        return sents[:limit]
    try:
        from datasets import load_dataset
    except ImportError:
        print("[corpus] `datasets` not installed; skipping Hugging Face corpus", file=sys.stderr)
        return []
    print(f"[corpus] streaming {dataset}" + (f" ({config})" if config else "") + " ...")
    try:
        ds = load_dataset(dataset, config, split="train", streaming=True)
    except Exception as exc:
        print(f"[corpus] could not load {dataset}: {exc}\n"
              f"[corpus] continuing with seed + lexicon data only", file=sys.stderr)
        return []
    seen: set[str] = set()
    sents: list[str] = []
    try:
        for row in ds:
            text = row.get(text_field) or ""
            for raw in SENT_SPLIT_RE.split(text):
                s = clean_corpus_sentence(raw)
                if s and s not in seen:
                    seen.add(s)
                    sents.append(s)
            if len(sents) >= limit:
                break
    except Exception as exc:
        print(f"[corpus] stream interrupted after {len(sents)} sentences: {exc}", file=sys.stderr)
    sents = sents[:limit]
    if sents:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("\n".join(sents) + "\n", encoding="utf-8")
        print(f"[corpus] cached {len(sents)} sentences to {cache_path}")
    return sents


# ---------------------------------------------------------------------------
# 4b. AI4Bharat Aksharantar: ~2.4M real Romanised<->Devanagari Nepali word pairs.
# ---------------------------------------------------------------------------
AKSH_ROMAN_RE = re.compile(r"^[a-z]{2,24}$")
AKSH_DEV_RE = re.compile(r"^[\u0900-\u0963\u0971-\u097F]{1,20}$")


def ensure_aksharantar(path: Path) -> Path | None:
    """Return the extracted nep_train.json, downloading nep.zip (~70 MB) if needed."""
    if path.exists():
        return path
    zip_path = path.parent / "nep.zip"
    if not zip_path.exists():
        try:
            from huggingface_hub import hf_hub_download
            print("[aksharantar] downloading nep.zip (~70 MB) from ai4bharat/Aksharantar ...")
            zip_path = Path(hf_hub_download("ai4bharat/Aksharantar", "nep.zip", repo_type="dataset",
                                            local_dir=str(path.parent)))
        except Exception as exc:
            print(f"[aksharantar] download failed ({exc}); continuing without it", file=sys.stderr)
            return None
    import zipfile
    try:
        with zipfile.ZipFile(zip_path) as z:
            z.extract(path.name, path.parent)
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        print(f"[aksharantar] could not extract {path.name} from {zip_path}: {exc}", file=sys.stderr)
        return None
    return path if path.exists() else None


def load_aksharantar(path: Path, needed: set[str], sample_n: int,
                     rng: random.Random) -> tuple[dict[str, list[str]], list[str]]:
    """One pass over the file. Returns (Devanagari word -> real spellings, sampled words).

    Pairs that clash with the curated chat lexicon are skipped: Aksharantar is mined
    from news text, so it maps e.g. "talai" to तलाई and "aile" to आइले, while in chat
    those are तँलाई and अहिले.
    """
    curated_romans = {v for vs in LEXICON.values() for v in vs}
    spellings: dict[str, list[str]] = {}
    sample: list[tuple[str, str]] = []
    n_ok = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            dev = normalize_devanagari(row.get("native word") or "")
            rom = (row.get("english word") or "").strip().lower()
            if not AKSH_ROMAN_RE.match(rom) or not AKSH_DEV_RE.match(dev):
                continue
            if dev in LEXICON or rom in curated_romans:
                continue
            if dev in needed:
                lst = spellings.setdefault(dev, [])
                if rom not in lst and len(lst) < 6:
                    lst.append(rom)
            n_ok += 1
            if len(sample) < sample_n:  # reservoir sample for vocabulary examples
                sample.append((dev, rom))
            else:
                j = rng.randrange(n_ok)
                if j < sample_n:
                    sample[j] = (dev, rom)
    for dev, rom in sample:
        lst = spellings.setdefault(dev, [])
        if rom not in lst:
            lst.append(rom)
    return spellings, [d for d, _ in sample]


# ---------------------------------------------------------------------------
# 4b. Chat vocabulary and sentences collected from Gemini (data/gemini/*.txt).
#   words_*.txt : "देवनागरी | spelling1, spelling2"   (same format as LEXICON_TEXT)
#   sents_*.txt : "roman as typed ||| देवनागरी"
# ---------------------------------------------------------------------------
_GEM_DEV_RE = re.compile(r"^[\u0900-\u097F\u200c\u200d ]+$")
_GEM_ROM_RE = re.compile(r"^[a-z0-9 ']+$")


def load_gemini(folder: Path) -> tuple[int, int, list[tuple[str, str]], list[str]]:
    """Merge Gemini word lists into LEXICON and return (new_words, new_spellings, pairs, sentences).

    Curated LEXICON entries win: a Gemini spelling that the curated lexicon already uses for a
    different word is dropped. Multi-word phrases are split word by word when the word counts
    match, so "के छ | k xa" teaches के->k and छ->xa.
    """
    if not folder.is_dir():
        return 0, 0, [], []
    curated_owner = {v: dev for dev, vs in LEXICON.items() for v in vs}
    new_words = new_spellings = 0

    def add(dev: str, rom: str) -> None:
        nonlocal new_words, new_spellings
        owner = curated_owner.get(rom)
        if owner is not None and owner != dev:
            return
        if dev not in LEXICON:
            LEXICON[dev] = []
            new_words += 1
        if rom not in LEXICON[dev]:
            LEXICON[dev].append(rom)
            new_spellings += 1

    for f in sorted(folder.glob("words_*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if "|" not in line:
                continue
            dev, roms = line.split("|", 1)
            dev = normalize_devanagari(dev).strip(DEV_STRIP + " ")
            if not dev or not _GEM_DEV_RE.match(dev):
                continue
            dev_words = dev.split()
            for rom in roms.split(","):
                rom = " ".join(rom.strip().lower().split())
                if not rom or not _GEM_ROM_RE.match(rom):
                    continue
                rom_words = rom.split()
                if len(dev_words) == 1 and len(rom_words) == 1:
                    add(dev, rom)
                elif len(dev_words) == len(rom_words):
                    for d, r in zip(dev_words, rom_words):
                        add(d, r)

    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for f in sorted(folder.glob("sents_*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if "|||" not in line:
                continue
            rom, dev = (x.strip() for x in line.split("|||", 1))
            rom = normalize_roman(rom)
            dev = normalize_devanagari(dev)
            if not rom or not dev or re.search(r"[\u0900-\u097F]", rom) or re.search(r"[A-Za-z]", dev):
                continue
            if (rom, dev) in seen:
                continue
            seen.add((rom, dev))
            pairs.append((rom, dev))
    sentences = list(dict.fromkeys(d for _, d in pairs))
    return new_words, new_spellings, pairs, sentences


def default_chat_dir() -> Path:
    """Your own data/gemini/ if you have one, else the bundled chat_data/ (rough slurs removed)."""
    own = Path("data/gemini")
    return own if any(own.glob("sents_*.txt")) else Path(__file__).resolve().parent / "chat_data"


def is_held_out(dev: str, every: int = 10) -> bool:
    """Stable held-out split: the same sentence is always in or out, however the data grows."""
    return int(hashlib.md5(dev.encode("utf-8")).hexdigest(), 16) % every == 0


def load_user_fixes(corrections: Path, overrides: Path) -> tuple[list[tuple[str, str]], int]:
    """Corrections saved from the web page ("roman ||| devanagari") and word overrides
    ("roman | devanagari"). Overrides become the first spelling of their word and are removed
    from every other word, so they beat both the curated and the Gemini lexicon."""
    pairs: list[tuple[str, str]] = []
    if corrections.is_file():
        for line in corrections.read_text(encoding="utf-8").splitlines():
            if "|||" not in line:
                continue
            rom, dev = (x.strip() for x in line.split("|||", 1))
            rom, dev = normalize_roman(rom), normalize_devanagari(dev)
            if rom and dev and not re.search(r"[A-Za-z]", dev) and (rom, dev) not in pairs:
                pairs.append((rom, dev))
    n_over = 0
    if overrides.is_file():
        for line in overrides.read_text(encoding="utf-8").splitlines():
            if "|" not in line or line.lstrip().startswith("#"):
                continue
            rom, dev = (x.strip() for x in line.split("|", 1))
            rom, dev = rom.lower(), normalize_devanagari(dev)
            if not rom or not dev:
                continue
            for other, variants in LEXICON.items():
                if other != dev and rom in variants:
                    variants.remove(rom)
            LEXICON.setdefault(dev, [])
            if rom in LEXICON[dev]:
                LEXICON[dev].remove(rom)
            LEXICON[dev].insert(0, rom)
            n_over += 1
    for dev in [d for d, v in LEXICON.items() if not v]:
        del LEXICON[dev]
    return pairs, n_over


# ---------------------------------------------------------------------------
# 5. Assemble examples.
# ---------------------------------------------------------------------------
def make_target(kind: str, rng: random.Random, seeds: list[str], corpus: list[str],
                aksh_words: list[str]) -> str:
    if kind == "seed":
        return rng.choice(seeds)
    if kind == "combo":
        k = rng.choice([2, 2, 2, 3, 3, 4, 5])
        return " ".join(rng.choice(seeds) for _ in range(k))
    if kind == "lex":
        words = list(LEXICON)
        return " ".join(rng.choice(words) for _ in range(rng.choice([1, 1, 2, 3])))
    if kind == "corpus":
        return rng.choice(corpus)
    if kind == "aksh":
        return " ".join(rng.choice(aksh_words) for _ in range(rng.choice([1, 1, 2, 3])))
    raise ValueError(kind)


def build_split(n: int, rng: random.Random, seeds: list[str], corpus: list[str],
                corpus_ratio: float, aksh_words: list[str], aksh_ratio: float,
                exclude: set[tuple[str, str]] | None = None,
                gem_pairs: list[tuple[str, str]] | None = None,
                gem_ratio: float = 0.0,
                fix_pairs: list[tuple[str, str]] | None = None,
                fix_ratio: float = 0.0) -> tuple[list[dict], Counter]:
    weights = {"seed": 0.45, "combo": 0.20, "lex": 0.08, "aksh": aksh_ratio, "corpus": corpus_ratio,
               "gem": gem_ratio, "fix": fix_ratio}
    if not corpus:
        weights["corpus"] = 0.0
    if not aksh_words:
        weights["aksh"] = 0.0
    if not gem_pairs:
        weights["gem"] = 0.0
    if not fix_pairs:
        weights["fix"] = 0.0
    kinds, probs = zip(*weights.items())
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set(exclude or ())
    counts: Counter = Counter()
    attempts = 0
    while len(rows) < n and attempts < n * 20:
        attempts += 1
        kind = rng.choices(kinds, weights=probs)[0]
        if kind in ("gem", "fix"):
            # Real chat typing (Gemini's, or a correction you saved), or a fresh noisy spelling
            # of the same sentence.
            gem_rom, target = rng.choice(gem_pairs if kind == "gem" else fix_pairs)
            roman = gem_rom if rng.random() < 0.5 else normalize_roman(NoisyRomanizer(rng).sentence(target))
        else:
            target = normalize_devanagari(make_target(kind, rng, seeds, corpus, aksh_words))
            roman = normalize_roman(NoisyRomanizer(rng).sentence(target))
        if not roman or re.search(r"[ऀ-ॿ]", roman):
            continue
        key = (roman, target)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"messages": build_messages(roman, target)})
        counts[kind] += 1
    if len(rows) < n:
        print(f"[warn] only produced {len(rows)} unique rows (asked for {n})", file=sys.stderr)
    rng.shuffle(rows)
    return rows, counts


ROMAN_WORD_RE = re.compile(r"[a-z0-9\-']+")
DEV_STRIP = "।॥?!,.;:\"'"


def build_draft_lexicon(rows: list[dict], min_count: int = 2) -> dict[str, str]:
    """Roman word -> most frequent Devanagari word, from word-aligned training rows.

    server.py uses this as a cheap *draft* for speculative decoding: the model
    verifies every drafted token, so a wrong guess only costs speed, never accuracy.
    """
    counts: dict[str, Counter] = {}
    for r in rows:
        roman_words = ROMAN_WORD_RE.findall(r["messages"][1]["content"])
        dev_words = [w.strip(DEV_STRIP) for w in r["messages"][2]["content"].split()]
        dev_words = [w for w in dev_words if w and w != "..."]
        if len(roman_words) != len(dev_words):
            continue  # word split/merge ("ghar ma" vs घरमा): alignment unknown
        for rw, dw in zip(roman_words, dev_words):
            counts.setdefault(rw, Counter())[dw] += 1
    lex: dict[str, str] = {}
    for rw, c in counts.items():
        dw, n = c.most_common(1)[0]
        if n >= min_count:
            lex[rw] = dw
    # Curated spellings fill any gaps (first Devanagari word registered wins).
    for dev, variants in LEXICON.items():
        for v in variants:
            if " " not in v:
                lex.setdefault(v, dev)
    return dict(sorted(lex.items()))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> bool:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--train-size", type=int, default=24000)
    ap.add_argument("--valid-size", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-hf", action="store_true", help="skip the Hugging Face corpus")
    ap.add_argument("--hf-dataset", default="wikimedia/wikipedia")
    ap.add_argument("--hf-config", default="20231101.ne")
    ap.add_argument("--hf-text-field", default="text")
    ap.add_argument("--max-corpus", type=int, default=9000, help="max corpus sentences to collect")
    ap.add_argument("--corpus-ratio", type=float, default=0.25,
                    help="sampling weight of corpus sentences (seed=0.45, combo=0.20, lex=0.10)")
    ap.add_argument("--refresh-corpus", action="store_true", help="re-download instead of using the cache")
    ap.add_argument("--aksharantar", default="data/aksharantar/nep_train.json",
                    help="AI4Bharat Aksharantar Nepali pairs (downloaded automatically if missing)")
    ap.add_argument("--no-aksharantar", action="store_true", help="skip the Aksharantar word pairs")
    ap.add_argument("--aksharantar-sample", type=int, default=80000,
                    help="Aksharantar words sampled for vocabulary examples")
    ap.add_argument("--aksh-ratio", type=float, default=0.10, help="sampling weight of Aksharantar examples")
    ap.add_argument("--gemini-dir", default=None,
                    help="folder with Gemini word lists (words_*.txt) and chat sentences (sents_*.txt); "
                         "default: data/gemini if present, else the bundled chat_data/")
    ap.add_argument("--no-gemini", action="store_true", help="ignore the Gemini word lists and sentences")
    ap.add_argument("--gem-ratio", type=float, default=0.12,
                    help="sampling weight of Gemini chat sentences with their original romanisation")
    ap.add_argument("--corrections", default="data/corrections.txt",
                    help="corrections saved from the web page (roman ||| devanagari)")
    ap.add_argument("--overrides", default="data/word_overrides.txt",
                    help="word overrides saved from the web page (roman | devanagari)")
    ap.add_argument("--fix-ratio", type=float, default=0.04,
                    help="sampling weight of your saved corrections (they repeat in many spellings)")
    ap.add_argument("--show", type=int, default=12, help="print N sample rows")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    rng = random.Random(args.seed)

    corpus: list[str] = []
    if not args.no_hf:
        corpus = fetch_hf_sentences(args.hf_dataset, args.hf_config, args.hf_text_field,
                                    args.max_corpus, out_dir / "corpus_ne.txt", args.refresh_corpus)
    rng.shuffle(corpus)
    n_valid_corpus = max(1, len(corpus) // 10) if corpus else 0
    valid_corpus, train_corpus = corpus[:n_valid_corpus], corpus[n_valid_corpus:]

    gem_train: list[tuple[str, str]] = []
    gem_valid: list[tuple[str, str]] = []
    if not args.no_gemini:
        n_words, n_spell, gem_pairs, gem_sents = load_gemini(Path(args.gemini_dir) if args.gemini_dir else default_chat_dir())
        if gem_pairs or n_words:
            gem_valid = [p for p in gem_pairs if is_held_out(p[1])]
            gem_train = [p for p in gem_pairs if not is_held_out(p[1])]
            # Training sentences also become seeds (re-romanised in many styles); the held-out
            # tenth stays out of training entirely.
            known = set(SEEDS)
            held_out = {d for _, d in gem_valid}
            SEEDS.extend(d for d in dict.fromkeys(d for _, d in gem_train) if d not in known and d not in held_out)
            print(f"[gemini] +{n_words} words, +{n_spell} spellings, "
                  f"{len(gem_pairs)} chat sentences ({len(gem_train)}/{len(gem_valid)} train/valid)")

    fix_pairs, n_over = load_user_fixes(Path(args.corrections), Path(args.overrides))
    if fix_pairs or n_over:
        print(f"[fixes] {len(fix_pairs)} saved corrections, {n_over} word overrides")

    aksh_words: list[str] = []
    if not args.no_aksharantar:
        aksh_path = ensure_aksharantar(Path(args.aksharantar))
        if aksh_path:
            needed = {w.strip(DEV_STRIP) for s in SEEDS + corpus for w in s.split()}
            spellings, aksh_words = load_aksharantar(aksh_path, needed, args.aksharantar_sample,
                                                     random.Random(args.seed + 3))
            AKSH_SPELLINGS.update(spellings)
            print(f"[aksharantar] {len(spellings)} words with real spellings, "
                  f"{len(aksh_words)} sampled for vocabulary examples")

    print(f"[data] {len(SEEDS)} seed sentences, {len(LEXICON)} lexicon entries, "
          f"{len(train_corpus)}/{len(valid_corpus)} corpus sentences (train/valid)")

    train, train_counts = build_split(args.train_size, random.Random(args.seed + 1),
                                      SEEDS, train_corpus, args.corpus_ratio,
                                      aksh_words, args.aksh_ratio,
                                      gem_pairs=gem_train, gem_ratio=args.gem_ratio,
                                      fix_pairs=fix_pairs, fix_ratio=args.fix_ratio)
    # Validation never repeats an exact (input, output) pair from training. Seed
    # sentences do recur with different spellings; corpus sentences are held out.
    train_keys = {(r["messages"][1]["content"], r["messages"][2]["content"]) for r in train}
    valid, valid_counts = build_split(args.valid_size, random.Random(args.seed + 2),
                                      SEEDS, valid_corpus, args.corpus_ratio,
                                      aksh_words, args.aksh_ratio, exclude=train_keys,
                                      gem_pairs=gem_valid, gem_ratio=args.gem_ratio)

    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "valid.jsonl", valid)
    draft_lex = build_draft_lexicon(train)
    (out_dir / "draft_lexicon.json").write_text(
        json.dumps(draft_lex, ensure_ascii=False, indent=0), encoding="utf-8")

    def avg_len(rows: list[dict], idx: int) -> float:
        return sum(len(r["messages"][idx]["content"]) for r in rows) / max(1, len(rows))

    print(f"[data] wrote {len(train)} train rows -> {out_dir / 'train.jsonl'}  {dict(train_counts)}")
    print(f"[data] wrote {len(valid)} valid rows -> {out_dir / 'valid.jsonl'}  {dict(valid_counts)}")
    print(f"[data] wrote {len(draft_lex)} draft-lexicon entries -> {out_dir / 'draft_lexicon.json'}")
    print(f"[data] avg chars: roman {avg_len(train, 1):.1f}, devanagari {avg_len(train, 2):.1f}")
    for r in train[: args.show]:
        print(f"  {r['messages'][1]['content']!r}\n    -> {r['messages'][2]['content']}")
    return bool(corpus) and not args.no_hf


if __name__ == "__main__":
    streamed = main()
    sys.stdout.flush()
    sys.stderr.flush()
    if streamed:
        # An abandoned `datasets` streaming iterator leaves non-daemon download
        # threads alive that keep the interpreter from exiting. All files are
        # written and closed at this point, so exit immediately.
        os._exit(0)
