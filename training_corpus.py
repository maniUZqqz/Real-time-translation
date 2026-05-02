"""
Built-in training corpus for ML engine.
Common phrases and sentences categorized by difficulty and topic.
Used for automated "Smart Train" - the model talks to other engines and learns.
"""

# Categories of training sentences organized by topic
# These are used when the "Smart Train" button is pressed
# The system picks sentences, translates them with another engine, and trains on the results

CORPUS = {
    "greetings": [
        "Hello, how are you?",
        "Good morning, I hope you slept well.",
        "Hi there! Nice to meet you.",
        "Good evening, how was your day?",
        "Welcome! Please come in.",
        "Hey, long time no see!",
        "Good afternoon, sir.",
        "How have you been lately?",
        "It's great to see you again.",
        "Goodbye, take care of yourself.",
    ],
    "daily_conversation": [
        "What time is it?",
        "Where is the nearest restaurant?",
        "Can you help me find my way?",
        "I would like a cup of coffee, please.",
        "How much does this cost?",
        "The weather is really nice today.",
        "I'm sorry, I don't understand.",
        "Could you please repeat that?",
        "Thank you very much for your help.",
        "Excuse me, where is the bathroom?",
        "I need to go to the airport.",
        "Can you recommend a good hotel?",
        "What do you do for a living?",
        "I have a meeting at three o'clock.",
        "Let me check my schedule.",
    ],
    "professional": [
        "I would like to schedule a meeting for next week.",
        "Please send me the report by the end of the day.",
        "We need to discuss the project timeline.",
        "The deadline has been extended by two weeks.",
        "I agree with your proposal.",
        "Let's review the quarterly results.",
        "We need to hire more developers.",
        "The client is satisfied with our work.",
        "Can you prepare a presentation for tomorrow?",
        "I will follow up with you via email.",
        "The budget needs to be approved first.",
        "We should consider alternative solutions.",
        "The team has completed the first phase.",
        "Please update the documentation accordingly.",
        "I recommend we move forward with this plan.",
    ],
    "technology": [
        "The software update is available for download.",
        "Please restart your computer to apply the changes.",
        "The website is currently under maintenance.",
        "We detected a security vulnerability in the system.",
        "The database needs to be backed up regularly.",
        "Artificial intelligence is changing the world.",
        "Cloud computing reduces infrastructure costs.",
        "The application crashed due to a memory leak.",
        "We need to optimize the search algorithm.",
        "Machine learning models require large datasets for training.",
        "The API response time is too slow.",
        "We should implement two-factor authentication.",
        "The server is experiencing high traffic.",
        "Data encryption is essential for security.",
        "The new feature has been deployed to production.",
    ],
    "emotions_feelings": [
        "I'm really happy to hear that news.",
        "I feel sad about what happened yesterday.",
        "This makes me very angry and frustrated.",
        "I'm excited about the upcoming trip.",
        "She was surprised by the unexpected gift.",
        "He is worried about the exam results.",
        "I'm grateful for everything you've done.",
        "They were disappointed with the outcome.",
        "I feel confident about this decision.",
        "She is nervous about the job interview.",
        "We are proud of your achievements.",
        "I'm confused about the instructions.",
        "He felt lonely after moving to a new city.",
        "I'm hopeful that things will improve soon.",
        "She was amazed by the beautiful scenery.",
    ],
    "complex_sentences": [
        "Although the weather was bad, we decided to go on the trip anyway.",
        "If I had known about the problem earlier, I would have fixed it immediately.",
        "The book that I read last week was one of the best I've ever read.",
        "Despite the challenges we faced, the project was completed on time.",
        "Not only did she finish the work, but she also helped her colleagues.",
        "The more you practice, the better you become at speaking the language.",
        "It is important to note that this solution may not work in all cases.",
        "Having considered all the options, we chose the most cost-effective one.",
        "The research suggests that regular exercise improves mental health significantly.",
        "Whether you agree or disagree, the decision has already been made.",
        "By the time we arrived at the station, the train had already left.",
        "She asked me if I could help her translate the document into Persian.",
        "The fact that he managed to finish the marathon is truly remarkable.",
        "In order to succeed in this competitive market, we need to innovate constantly.",
        "What surprised me the most was how quickly they adapted to the new system.",
    ],
    "idioms_expressions": [
        "It's raining cats and dogs outside.",
        "You should not put all your eggs in one basket.",
        "Actions speak louder than words.",
        "Every cloud has a silver lining.",
        "Don't judge a book by its cover.",
        "Better late than never.",
        "Practice makes perfect.",
        "Time flies when you're having fun.",
        "The early bird catches the worm.",
        "When in Rome, do as the Romans do.",
        "You can't have your cake and eat it too.",
        "Honesty is the best policy.",
        "Knowledge is power.",
        "Where there's a will, there's a way.",
        "Two heads are better than one.",
    ],
    "academic": [
        "The study was conducted over a period of three years.",
        "The results indicate a strong correlation between the two variables.",
        "Further research is needed to validate these findings.",
        "The methodology used in this experiment has several limitations.",
        "According to recent studies, climate change affects biodiversity.",
        "The hypothesis was tested using a randomized controlled trial.",
        "Data analysis revealed significant differences between the groups.",
        "The literature review covers publications from the last decade.",
        "Statistical methods were applied to ensure the reliability of results.",
        "The conclusion is supported by empirical evidence from multiple sources.",
    ],
    "medical": [
        "The patient needs to take this medication twice a day.",
        "Please schedule an appointment with the doctor.",
        "The blood test results will be ready tomorrow.",
        "The surgery was successful and the patient is recovering.",
        "You should drink plenty of water and get enough rest.",
        "The symptoms include fever, headache, and fatigue.",
        "Vaccination is the most effective way to prevent this disease.",
        "The doctor recommended physical therapy for the back pain.",
        "Mental health is just as important as physical health.",
        "Regular checkups can help detect problems early.",
    ],
    "legal_formal": [
        "The terms and conditions of this agreement are legally binding.",
        "The defendant has the right to remain silent.",
        "All parties must comply with the regulations set forth in this document.",
        "The contract shall be effective from the date of signing.",
        "Any disputes arising from this agreement shall be resolved through arbitration.",
        "The company reserves the right to modify these terms at any time.",
        "Confidential information must not be disclosed to third parties.",
        "The court ruled in favor of the plaintiff.",
        "A formal written notice must be provided at least thirty days in advance.",
        "Intellectual property rights are protected under international law.",
    ],
}


def get_all_sentences() -> list:
    """Get all sentences from all categories."""
    all_sents = []
    for sentences in CORPUS.values():
        all_sents.extend(sentences)
    return all_sents


def get_sentences_by_category(category: str) -> list:
    """Get sentences from a specific category."""
    return CORPUS.get(category, [])


def get_categories() -> list:
    """Get list of available categories."""
    return list(CORPUS.keys())


def get_random_batch(size: int = 20, categories: list = None) -> list:
    """Get a random batch of sentences, optionally filtered by categories."""
    import random
    if categories:
        pool = []
        for cat in categories:
            pool.extend(CORPUS.get(cat, []))
    else:
        pool = get_all_sentences()
    return random.sample(pool, min(size, len(pool)))


def get_category_display_names() -> dict:
    """Get human-readable category names."""
    return {
        "greetings": "Greetings & Introductions",
        "daily_conversation": "Daily Conversation",
        "professional": "Professional & Business",
        "technology": "Technology & Computing",
        "emotions_feelings": "Emotions & Feelings",
        "complex_sentences": "Complex Sentences",
        "idioms_expressions": "Idioms & Expressions",
        "academic": "Academic & Research",
        "medical": "Medical & Health",
        "legal_formal": "Legal & Formal",
    }
