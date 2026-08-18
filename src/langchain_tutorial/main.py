from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

import os

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI


def main():
    print("Hello from web search!")

    information = """
    Elden Ring[b] is a 2022 action role-playing game directed by Hidetaka Miyazaki with worldbuilding provided by the American fantasy writer George R. R. Martin. Developed by FromSoftware and published by Bandai Namco Entertainment, it was first released on February 25, 2022 for PlayStation 4, PlayStation 5, Windows, Xbox One and Xbox Series X/S. Set in the Lands Between, players control a customizable player character on a quest to repair the Elden Ring and become the new Elden Lord.

    Elden Ring is presented through a third-person perspective with players freely roaming its open world. The six main areas can be traversed using the player character's steed Torrent. Linear, hidden dungeons can be explored to find useful items. Players engage enemies using various weapons and magic spells, and can focus on non-direct engagement enabled by stealth mechanics. Throughout the game's world, checkpoints enable fast travel and allow players to improve their attributes using an in-game currency called runes. Elden Ring features an online multiplayer mode in which players join through cooperative play to fight bosses or engage in player versus player combat.

    FromSoftware wanted to create an open-world game based on Dark Souls. Miyazaki admired Martin's previous work and hoped that his contributions would produce a more accessible narrative than those of the company's earlier games. Martin was given freedom to design the backstory, while Miyazaki acted as lead writer for the in-game narrative. The developers concentrated on environmental scale and the story; the scale required the construction of several structures around its world.
    """

    summary = """
    Given the summary of the game {information}, please provide a concise summary of the game in 3-4 sentences.
    Then provide a brief analysis of its gameplay mechanics.
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary
    )

    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.0, max_tokens=500)

    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})
    print("Summary and Analysis:\n", response.content)


if __name__ == "__main__":
    main()
