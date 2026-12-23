"""Build a small, meaning-matched multilingual retrieval benchmark."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ("en", "hi", "roman")


def languages(english, hindi, romanized):
    return dict(zip(LANGUAGES, (english, hindi, romanized)))


PREFERENCE_NAMES = [
    languages("Maya", "माया", "Maya"),
    languages("Aman", "अमन", "Aman"),
    languages("Kavya", "काव्या", "Kavya"),
    languages("Rohan", "रोहन", "Rohan"),
    languages("Sana", "सना", "Sana"),
]

FACT_NAMES = [
    languages("Ishaan", "ईशान", "Ishaan"),
    languages("Priya", "प्रिया", "Priya"),
    languages("Neha", "नेहा", "Neha"),
    languages("Aditya", "आदित्य", "Aditya"),
    languages("Meera", "मीरा", "Meera"),
]


def same_subjects(names):
    return [(name, name) for name in names]


def reference_subjects(prefix):
    # IDs differ by one character; the rejected ID never belongs to a target.
    return [(languages(f"{prefix}-{number}A", f"{prefix}-{number}A", f"{prefix}-{number}A"),
             languages(f"{prefix}-{number}B", f"{prefix}-{number}B", f"{prefix}-{number}B"))
            for number in range(4101, 4106)]


def add_group(scenarios, category, kind, subject_pairs, values, memory_template, query_template, negative_template):
    for index, ((subject, negative_subject), (answer, negative_answer)) in enumerate(zip(subject_pairs, values, strict=True), 1):
        case_id = f"{category}-{kind}-{index:02d}"
        scenarios.append({
            "id": case_id,
            "category": category,
            "kind": kind,
            "answer": answer,
            "gold_id": f"{case_id}-gold",
            "distractor_id": f"{case_id}-negative",
            "memory": {lang: memory_template[lang].format(subject=subject[lang], value=answer[lang]) for lang in LANGUAGES},
            "query": {lang: query_template[lang].format(subject=subject[lang]) for lang in LANGUAGES},
            "distractor": {lang: negative_template[lang].format(subject=negative_subject[lang], value=negative_answer[lang]) for lang in LANGUAGES},
        })


def build_scenarios():
    rows = []

    add_group(rows, "preference", "drink", same_subjects(PREFERENCE_NAMES), [
        (languages("masala tea", "मसाला चाय", "masala chai"), languages("lemonade", "नींबू पानी", "nimbu pani")),
        (languages("black coffee", "काली कॉफी", "black coffee"), languages("green tea", "हरी चाय", "hari chai")),
        (languages("orange juice", "संतरे का जूस", "santre ka juice"), languages("milk", "दूध", "doodh")),
        (languages("hot chocolate", "हॉट चॉकलेट", "hot chocolate"), languages("buttermilk", "छाछ", "chhachh")),
        (languages("ginger tea", "अदरक की चाय", "adrak ki chai"), languages("coconut water", "नारियल पानी", "nariyal pani")),
    ], languages("{subject} prefers {value} at breakfast.", "नाश्ते में {subject} को {value} पसंद है।", "Nashte mein {subject} ko {value} pasand hai."),
        languages("What does {subject} like to drink at breakfast?", "नाश्ते में {subject} क्या पीना पसंद करते हैं?", "Nashte mein {subject} kya peena pasand karte hain?"),
        languages("{subject} prefers {value} in the evening.", "शाम को {subject} को {value} पसंद है।", "Shaam ko {subject} ko {value} pasand hai."))

    add_group(rows, "preference", "lunch", same_subjects(PREFERENCE_NAMES), [
        (languages("rajma rice", "राजमा चावल", "rajma chawal"), languages("dal roti", "दाल रोटी", "dal roti")),
        (languages("vegetable pulao", "सब्ज़ी पुलाव", "sabzi pulao"), languages("khichdi", "खिचड़ी", "khichdi")),
        (languages("paneer sandwich", "पनीर सैंडविच", "paneer sandwich"), languages("noodles", "नूडल्स", "noodles")),
        (languages("chole bhature", "छोले भटूरे", "chole bhature"), languages("vegetable soup", "सब्ज़ी का सूप", "sabzi ka soup")),
        (languages("idli sambar", "इडली सांभर", "idli sambar"), languages("dosa", "डोसा", "dosa")),
    ], languages("For lunch, {subject} usually chooses {value}.", "दोपहर के खाने में {subject} की पसंद {value} है।", "Dopahar ke khane mein {subject} ki pasand {value} hai."),
        languages("What is {subject}'s usual lunch?", "{subject} दोपहर के खाने में आम तौर पर क्या खाते हैं?", "{subject} dopahar ke khane mein aam taur par kya khate hain?"),
        languages("For dinner, {subject} usually chooses {value}.", "रात के खाने में {subject} की पसंद {value} है।", "Raat ke khane mein {subject} ki pasand {value} hai."))

    add_group(rows, "preference", "commute", same_subjects(PREFERENCE_NAMES), [
        (languages("the metro", "मेट्रो", "metro"), languages("a taxi", "टैक्सी", "taxi")),
        (languages("a bicycle", "साइकिल", "cycle"), languages("the bus", "बस", "bus")),
        (languages("the bus", "बस", "bus"), languages("an auto-rickshaw", "ऑटो रिक्शा", "auto rickshaw")),
        (languages("a scooter", "स्कूटर", "scooter"), languages("the metro", "मेट्रो", "metro")),
        (languages("walking", "पैदल जाना", "paidal jana"), languages("a bicycle", "साइकिल", "cycle")),
    ], languages("{subject}'s preferred way to commute to work is {value}.", "काम पर जाने के लिए {subject} की पसंद {value} है।", "Kaam par jaane ke liye {subject} ki pasand {value} hai."),
        languages("How does {subject} prefer to travel to work?", "{subject} काम पर कैसे जाना पसंद करते हैं?", "{subject} kaam par kaise jaana pasand karte hain?"),
        languages("For weekend outings, {subject} prefers {value}.", "सप्ताहांत में घूमने जाने के लिए {subject} की पसंद {value} है।", "Weekend mein ghoomne jaane ke liye {subject} ki pasand {value} hai."))

    add_group(rows, "preference", "weekend", same_subjects(PREFERENCE_NAMES), [
        (languages("playing badminton", "बैडमिंटन खेलना", "badminton khelna"), languages("reading novels", "उपन्यास पढ़ना", "upanyas padhna")),
        (languages("going hiking", "पहाड़ों पर घूमना", "pahadon par ghoomna"), languages("painting", "चित्र बनाना", "chitra banana")),
        (languages("baking cakes", "केक बनाना", "cake banana"), languages("listening to music", "संगीत सुनना", "sangeet sunna")),
        (languages("swimming", "तैरना", "tairna"), languages("playing chess", "शतरंज खेलना", "shatranj khelna")),
        (languages("gardening", "बागवानी करना", "bagwani karna"), languages("watching documentaries", "डॉक्यूमेंट्री देखना", "documentary dekhna")),
    ], languages("On weekends, {subject} enjoys {value}.", "सप्ताहांत में {subject} को {value} पसंद है।", "Weekend mein {subject} ko {value} pasand hai."),
        languages("What does {subject} enjoy doing on weekends?", "सप्ताहांत में {subject} क्या करना पसंद करते हैं?", "Weekend mein {subject} kya karna pasand karte hain?"),
        languages("On weekdays after work, {subject} enjoys {value}.", "हफ्ते के काम वाले दिनों में काम के बाद {subject} को {value} पसंद है।", "Hafta ke kaam wale dinon mein kaam ke baad {subject} ko {value} pasand hai."))

    add_group(rows, "identifier", "train", reference_subjects("TR"), [
        (languages("7 PM", "शाम 7 बजे", "shaam 7 baje"), languages("4 PM", "शाम 4 बजे", "shaam 4 baje")),
        (languages("6 AM", "सुबह 6 बजे", "subah 6 baje"), languages("9 AM", "सुबह 9 बजे", "subah 9 baje")),
        (languages("2 PM", "दोपहर 2 बजे", "dopahar 2 baje"), languages("11 AM", "सुबह 11 बजे", "subah 11 baje")),
        (languages("10 PM", "रात 10 बजे", "raat 10 baje"), languages("8 PM", "रात 8 बजे", "raat 8 baje")),
        (languages("12 noon", "दोपहर 12 बजे", "dopahar 12 baje"), languages("3 PM", "दोपहर 3 बजे", "dopahar 3 baje")),
    ], languages("The train with booking reference {subject} departs at {value}.", "बुकिंग नंबर {subject} वाली ट्रेन {value} निकलती है।", "Booking number {subject} wali train {value} nikalti hai."),
        languages("When does the train booked as {subject} depart?", "बुकिंग नंबर {subject} वाली ट्रेन कब निकलती है?", "Booking number {subject} wali train kab nikalti hai?"),
        languages("The train with booking reference {subject} departs at {value}.", "बुकिंग नंबर {subject} वाली ट्रेन {value} निकलती है।", "Booking number {subject} wali train {value} nikalti hai."))

    add_group(rows, "identifier", "support", reference_subjects("SUP"), [
        (languages("awaiting a refund", "रिफंड का इंतज़ार", "refund ka intezar"), languages("closed", "बंद", "band")),
        (languages("assigned to engineering", "इंजीनियरिंग टीम को सौंपा गया", "engineering team ko saunpa gaya"), languages("awaiting customer reply", "ग्राहक के जवाब का इंतज़ार", "customer ke jawab ka intezar")),
        (languages("resolved", "हल हो गया", "hal ho gaya"), languages("open", "खुला", "khula")),
        (languages("awaiting payment confirmation", "भुगतान की पुष्टि का इंतज़ार", "payment ki pushti ka intezar"), languages("cancelled", "रद्द", "radd")),
        (languages("under review", "समीक्षा में", "samikhsha mein"), languages("escalated", "वरिष्ठ टीम को भेजा गया", "senior team ko bheja gaya")),
    ], languages("The support ticket {subject} has status: {value}.", "सपोर्ट टिकट {subject} की स्थिति है: {value}।", "Support ticket {subject} ki status hai: {value}."),
        languages("What is the status of support ticket {subject}?", "सपोर्ट टिकट {subject} की स्थिति क्या है?", "Support ticket {subject} ki status kya hai?"),
        languages("The support ticket {subject} has status: {value}.", "सपोर्ट टिकट {subject} की स्थिति है: {value}।", "Support ticket {subject} ki status hai: {value}."))

    add_group(rows, "identifier", "parcel", reference_subjects("PKG"), [
        (languages("Pune", "पुणे", "Pune"), languages("Mumbai", "मुंबई", "Mumbai")),
        (languages("Jaipur", "जयपुर", "Jaipur"), languages("Jodhpur", "जोधपुर", "Jodhpur")),
        (languages("Lucknow", "लखनऊ", "Lucknow"), languages("Kanpur", "कानपुर", "Kanpur")),
        (languages("Chennai", "चेन्नई", "Chennai"), languages("Bengaluru", "बेंगलुरु", "Bengaluru")),
        (languages("Patna", "पटना", "Patna"), languages("Ranchi", "रांची", "Ranchi")),
    ], languages("Parcel {subject} is being delivered to {value}.", "पार्सल {subject} को {value} भेजा जा रहा है।", "Parcel {subject} ko {value} bheja ja raha hai."),
        languages("Which city is the parcel {subject} going to?", "पार्सल {subject} कौन से शहर जा रहा है?", "Parcel {subject} kaun se shehar ja raha hai?"),
        languages("Parcel {subject} is being delivered to {value}.", "पार्सल {subject} को {value} भेजा जा रहा है।", "Parcel {subject} ko {value} bheja ja raha hai."))

    add_group(rows, "identifier", "room", reference_subjects("MTG"), [
        (languages("Room 201", "कमरा 201", "kamra 201"), languages("Room 202", "कमरा 202", "kamra 202")),
        (languages("Room 314", "कमरा 314", "kamra 314"), languages("Room 315", "कमरा 315", "kamra 315")),
        (languages("Room 105", "कमरा 105", "kamra 105"), languages("Room 106", "कमरा 106", "kamra 106")),
        (languages("Room 408", "कमरा 408", "kamra 408"), languages("Room 409", "कमरा 409", "kamra 409")),
        (languages("Room 512", "कमरा 512", "kamra 512"), languages("Room 513", "कमरा 513", "kamra 513")),
    ], languages("Meeting reservation {subject} is for {value}.", "मीटिंग बुकिंग {subject} के लिए {value} तय है।", "Meeting booking {subject} ke liye {value} tay hai."),
        languages("Which room is reserved for meeting {subject}?", "मीटिंग {subject} के लिए कौन सा कमरा बुक है?", "Meeting {subject} ke liye kaunsa kamra book hai?"),
        languages("Meeting reservation {subject} is for {value}.", "मीटिंग बुकिंग {subject} के लिए {value} तय है।", "Meeting booking {subject} ke liye {value} tay hai."))

    add_group(rows, "fact", "library", same_subjects(FACT_NAMES), [
        (languages("Central Library", "केंद्रीय पुस्तकालय", "Kendriya library"), languages("North Library", "उत्तर पुस्तकालय", "Uttar library")),
        (languages("East Library", "पूर्व पुस्तकालय", "Purv library"), languages("West Library", "पश्चिम पुस्तकालय", "Paschim library")),
        (languages("Science Library", "विज्ञान पुस्तकालय", "Vigyan library"), languages("Arts Library", "कला पुस्तकालय", "Kala library")),
        (languages("Riverside Library", "नदी किनारे का पुस्तकालय", "nadi kinare ka library"), languages("Town Library", "नगर पुस्तकालय", "Nagar library")),
        (languages("Engineering Library", "इंजीनियरिंग पुस्तकालय", "Engineering library"), languages("Medical Library", "चिकित्सा पुस्तकालय", "Chikitsa library")),
    ], languages("{subject}'s current library membership is at the {value}.", "{subject} की वर्तमान पुस्तकालय सदस्यता {value} में है।", "{subject} ki current library membership {value} mein hai."),
        languages("Which library is {subject} currently a member of?", "{subject} अभी किस पुस्तकालय के सदस्य हैं?", "{subject} abhi kis library ke member hain?"),
        languages("Last year, {subject}'s library membership was at the {value}.", "पिछले साल {subject} की पुस्तकालय सदस्यता {value} में थी।", "Pichhle saal {subject} ki library membership {value} mein thi."))

    add_group(rows, "fact", "lab", same_subjects(FACT_NAMES), [
        (languages("Monday", "सोमवार", "Somvaar"), languages("Wednesday", "बुधवार", "Budhvaar")),
        (languages("Tuesday", "मंगलवार", "Mangalvaar"), languages("Thursday", "गुरुवार", "Guruvaar")),
        (languages("Friday", "शुक्रवार", "Shukravaar"), languages("Monday", "सोमवार", "Somvaar")),
        (languages("Wednesday", "बुधवार", "Budhvaar"), languages("Friday", "शुक्रवार", "Shukravaar")),
        (languages("Thursday", "गुरुवार", "Guruvaar"), languages("Tuesday", "मंगलवार", "Mangalvaar")),
    ], languages("{subject}'s electronics lab takes place every {value}.", "{subject} की इलेक्ट्रॉनिक्स लैब हर {value} होती है।", "{subject} ki electronics lab har {value} hoti hai."),
        languages("On which day does {subject} have the electronics lab?", "{subject} की इलेक्ट्रॉनिक्स लैब किस दिन होती है?", "{subject} ki electronics lab kis din hoti hai?"),
        languages("{subject}'s physics lab takes place every {value}.", "{subject} की भौतिकी लैब हर {value} होती है।", "{subject} ki physics lab har {value} hoti hai."))

    add_group(rows, "fact", "deadline", same_subjects(FACT_NAMES), [
        (languages("15 January", "15 जनवरी", "15 January"), languages("22 January", "22 जनवरी", "22 January")),
        (languages("4 February", "4 फ़रवरी", "4 February"), languages("11 February", "11 फ़रवरी", "11 February")),
        (languages("12 March", "12 मार्च", "12 March"), languages("20 March", "20 मार्च", "20 March")),
        (languages("8 April", "8 अप्रैल", "8 April"), languages("18 April", "18 अप्रैल", "18 April")),
        (languages("3 May", "3 मई", "3 May"), languages("10 May", "10 मई", "10 May")),
    ], languages("{subject} must submit the robotics project report on {value}.", "{subject} को रोबोटिक्स प्रोजेक्ट की रिपोर्ट {value} को जमा करनी है।", "{subject} ko robotics project ki report {value} ko jama karni hai."),
        languages("When is {subject}'s robotics project report due?", "{subject} की रोबोटिक्स प्रोजेक्ट रिपोर्ट कब जमा करनी है?", "{subject} ki robotics project report kab jama karni hai?"),
        languages("{subject} must submit the physics assignment on {value}.", "{subject} को भौतिकी का असाइनमेंट {value} को जमा करना है।", "{subject} ko physics ka assignment {value} ko jama karna hai."))

    add_group(rows, "fact", "pet", same_subjects(FACT_NAMES), [
        (languages("Bruno", "ब्रूनो", "Bruno"), languages("Milo", "माइलो", "Milo")),
        (languages("Moti", "मोती", "Moti"), languages("Chiku", "चीकू", "Chiku")),
        (languages("Snowy", "स्नोई", "Snowy"), languages("Golu", "गोलू", "Golu")),
        (languages("Sheru", "शेरू", "Sheru"), languages("Biscuit", "बिस्कुट", "Biscuit")),
        (languages("Kesar", "केसर", "Kesar"), languages("Misty", "मिस्टी", "Misty")),
    ], languages("{subject}'s pet dog is named {value}.", "{subject} के पालतू कुत्ते का नाम {value} है।", "{subject} ke paltu kutte ka naam {value} hai."),
        languages("What is the name of {subject}'s dog?", "{subject} के कुत्ते का नाम क्या है?", "{subject} ke kutte ka naam kya hai?"),
        languages("{subject}'s pet cat is named {value}.", "{subject} की पालतू बिल्ली का नाम {value} है।", "{subject} ki paltu billi ka naam {value} hai."))

    return rows


def validate(scenarios):
    if len(scenarios) != 60 or len({row["id"] for row in scenarios}) != 60:
        raise ValueError("Expected 60 distinct scenarios")
    for lang in LANGUAGES:
        texts = [row[field][lang] for row in scenarios for field in ("memory", "distractor")]
        queries = [row["query"][lang] for row in scenarios]
        if len(set(texts)) != 120 or len(set(queries)) != 60:
            raise ValueError(f"Duplicate corpus text or query in {lang}")
        for row in scenarios:
            if row["answer"][lang] not in row["memory"][lang]:
                raise ValueError(f"Missing labeled answer in {row['id']} ({lang})")


def main():
    scenarios = build_scenarios()
    validate(scenarios)
    destination = ROOT / "dataset" / "scenarios.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps({"version": 1, "languages": list(LANGUAGES), "scenarios": scenarios}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\r\n",
    )
    print(f"Wrote {len(scenarios)} scenarios, 360 memory records across the three corpora, and 540 paired queries.")


if __name__ == "__main__":
    main()
