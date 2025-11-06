import express from "express";
import dotenv from "dotenv";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { AgentExecutor, createToolCallingAgent } from "langchain/agents";
import { DynamicStructuredTool } from "@langchain/core/tools";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { z } from 'zod';
import path from "path";
import { fileURLToPath } from 'url';

dotenv.config();

const port = 3000;
const app = express();
app.use(express.json());

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);


const model = new ChatGoogleGenerativeAI({
    model: "gemini-2.5-flash",
    maxOutputTokens: 8192,
    temperature: 0.7,
    apiKey: process.env.GOOGLE_API_KEY,
});

const getMenuTool = new DynamicStructuredTool({
    name: "getMenuTool",
    description: "Returns the final answer for today's menu for the given category (breakfast, lunch, or dinner). Use this tool to directly answer the user's menu question.",
    schema: z.object({
        category: z.string().describe("Type of food. Example: breakfast, lunch, dinner"),
    }),
    func: async ({ category }) => {
        const menus = {
            breakfast: "Aloo Paratha, Uttapam, Dosa",
            lunch: "Dal fry, Biryani, Jeera rice",
            dinner: "Gulab jamun, Raita, Salad",
        };
        return menus[category.toLowerCase()] || "No menu found for this category.";
    }
});

const prompt = ChatPromptTemplate.fromMessages([
    ["system",
     "You are a helpful assistant for a restaurant. " +
     "You have access to a tool named `getMenuTool` which can provide today's menu for 'breakfast', 'lunch', or 'dinner'. " +
     "When a user asks for a menu, you MUST use the `getMenuTool` with the appropriate category. " +
     "For example, if the user asks 'What is for lunch?', you should call `getMenuTool` with `category='lunch'`. " +
     "Today's date is " + new Date().toLocaleDateString('en-US') + "."
    ],
    ["placeholder", "{chat_history}"],
    ["human", "{input}"],
    ["ai", "{agent_scratchpad}"]
]);


const agent = await createToolCallingAgent({
    llm: model,
    tools: [getMenuTool],
    prompt,
});

const executor = await AgentExecutor.fromAgentAndTools({
    agent,
    tools: [getMenuTool],
    verbose: true, 
    maxIterations: 3, 
    returnIntermediateSteps: true,
});

app.use(express.static(path.join(__dirname, 'public')));

app.get('/', (req, res) => {
    res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.post('/api/chat', async (req, expressRes) => {
    const userInput = req.body.input;
    console.log("userInput : ", userInput);

    try {
        const agentResponse = await executor.invoke({
            input: userInput,
            chat_history: [],
        });
        console.log("Agent full Response : ", agentResponse);

        if (agentResponse.output) {
            return expressRes.json({ output: agentResponse.output });
        }
        expressRes.status(500).json({ output: "Agent couldn't find a direct answer." });
    } catch (err) {
        console.error("Error in /api/chat route:", err);
        expressRes.status(500).json({ output: "Sorry, something went wrong. Please try again!" });
    }
});

app.listen(port, () => {
    console.log(`Server is running on port http://localhost:${port}`);
});