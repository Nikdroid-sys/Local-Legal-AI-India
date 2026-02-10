import React, { useState } from 'react';
import axios from 'axios';
import './App.css';
import ChatWindow from './components/ChatWindow';
import ChatInput from './components/ChatInput';
import { motion, AnimatePresence } from 'framer-motion';

interface SummarizedCitation {
  source_type: string;
  title: string;
  court: string | null;
  citation: string;
  pinpoint: string;
  principle: string;
  abridged_quote: string;
}

interface Message {
  type: 'user' | 'bot' | 'system';
  content: string | JSX.Element;
  timestamp: string;
  summarized_citations?: SummarizedCitation[];
  citationValidation?: { is_valid: boolean; message: string };
  isStreaming?: boolean;
  attachments?: File[];
  plan?: string;
  useStreaming?: boolean;
}

interface SearchResult {
  chunk_id: string;
  content: string;
  metadata: any;
  score: number;
}

const App: React.FC = () => {
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const BACKEND_URL = 'http://localhost:8000';

  const addMessage = (message: Message) => {
    setMessages((prevMessages) => [...prevMessages, message]);
  };

  const updateLastBotMessage = (chunk: string) => {
    setMessages((prevMessages) => {
      const lastMessage = prevMessages[prevMessages.length - 1];
      if (lastMessage && lastMessage.type === 'bot' && lastMessage.isStreaming) {
        return [
          ...prevMessages.slice(0, prevMessages.length - 1),
          { ...lastMessage, content: lastMessage.content + chunk },
        ];
      }
      return prevMessages;
    });
  };

  const handleError = (error: any, context: string) => {
    console.error(`Error ${context}:`, error);
    addMessage({
      type: 'system',
      content: `An error occurred: ${error.message}. Please check the console for details.`,
      timestamp: new Date().toLocaleTimeString(),
    });
  };

  const finalizeLastBotMessage = () => {
    setMessages((prevMessages) => {
      const lastMessage = prevMessages[prevMessages.length - 1];
      if (lastMessage && lastMessage.type === 'bot' && lastMessage.isStreaming) {
        return [
          ...prevMessages.slice(0, prevMessages.length - 1),
          { ...lastMessage, isStreaming: false },
        ];
      }
      return prevMessages;
    });
  };

  const handleSendMessage = async (messageText: string, attachments: File[], plan?: string) => {
    const userMessage: Message = {
      type: 'user',
      content: messageText,
      timestamp: new Date().toLocaleTimeString(),
      attachments: attachments,
      plan: plan,
    };
    addMessage(userMessage);
    setLoading(true);

    addMessage({
      type: 'bot',
      content: '',
      timestamp: new Date().toLocaleTimeString(),
      isStreaming: true,
    });

    try {
      const formData = new FormData();
      formData.append('query', messageText);
      formData.append('plan', plan || 'Legal Reasoning');
      formData.append('metadata_filters', JSON.stringify({}));
      formData.append('history', JSON.stringify(messages.slice(0, messages.length)));

      if (attachments.length > 0) {
        formData.append('file', attachments[0]);
      }

      const response = await axios.post(`${BACKEND_URL}/rag-query`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      if (response.data.status === 'failed') {
        updateLastBotMessage(`RAG Query Failed: ${response.data.message}.`);
      } else {
        setMessages((prevMessages) => {
          const lastMessage = prevMessages[prevMessages.length - 1];
          if (lastMessage && lastMessage.type === 'bot' && lastMessage.isStreaming) {
            return [
              ...prevMessages.slice(0, prevMessages.length - 1),
              { ...lastMessage, content: response.data.answer, isStreaming: false, summarized_citations: response.data.relevant_sources_used, citationValidation: response.data.citation_validation },
            ];
          }
          return prevMessages;
        });
      }
    } catch (error: any) {
      handleError(error, 'sending message');
      finalizeLastBotMessage();
    } finally {
      setLoading(false);
    }
  };

  const handleSearch = async (query: string) => {
    addMessage({ type: 'user', content: `Searching for: "${query}"`, timestamp: new Date().toLocaleTimeString() });
    setLoading(true);
    try {
      const payload = {
        query: query,
        metadata_filters: {},
      };
      const response = await axios.post(`${BACKEND_URL}/search`, payload);
      
      if (response.data.results && response.data.results.length > 0) {
        const searchResultsContent = (
          <div>
            <h3>Top Search Results for "{query}":</h3>
            {response.data.results.map((result: SearchResult, index: number) => (
              <div key={index} style={{ marginBottom: '10px', border: '1px solid var(--color-border)', padding: '10px', borderRadius: '5px' }}>
                <h4>{result.chunk_id} (Score: {result.score.toFixed(4)})</h4>
                <p>{result.content}</p>
                <p style={{ fontSize: '0.8em', color: 'var(--color-text-secondary)' }}>Metadata: {JSON.stringify(result.metadata)}</p>
              </div>
            ))}
          </div>
        );
        addMessage({ type: 'bot', content: searchResultsContent, timestamp: new Date().toLocaleTimeString() });
      } else {
        addMessage({ type: 'bot', content: `No search results found for "${query}".`, timestamp: new Date().toLocaleTimeString() });
      }
    } catch (error: any) {
      handleError(error, 'searching');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <main className={`app-main ${messages.length === 0 ? 'welcome-mode' : ''}`}>
        <AnimatePresence mode="wait">
          {messages.length === 0 ? (
            <motion.div
              key="welcome"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.5, type: 'spring' }}
              className="welcome-message"
            >
              <h2>Welcome to your Legal AI Assistant</h2>
              <p>You can ask questions, summarize documents, or search for legal precedents.</p>
            </motion.div>
          ) : (
            <motion.div
              key="chat"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.5 }}
              style={{ flexGrow: 1, display: 'flex', flexDirection: 'column', width: '100%' }}
            >
              <ChatWindow messages={messages} />
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      <footer className="app-footer">
        <ChatInput onSendMessage={handleSendMessage} onSearch={handleSearch} loading={loading} />
        <motion.p
          className="footer-copyright"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.5 }}
        >
          © 2026 Legal AI System
        </motion.p>
      </footer>
    </div>
  );
};

export default App;
