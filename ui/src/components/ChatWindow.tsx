import React, { useRef, useEffect } from 'react';
import MessageBubble from './MessageBubble';
import './ChatWindow.css';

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
  content: any;
  timestamp: string;
  summarized_citations?: SummarizedCitation[];
  citationValidation?: { is_valid: boolean; message: string };
  isStreaming?: boolean;
}

interface ChatWindowProps {
  messages: Message[];
}

const ChatWindow: React.FC<ChatWindowProps> = ({ messages }) => {
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  return (
    <div className="chat-window-container">
      <div className="chat-messages">
        {messages.map((msg, index) => (
          <MessageBubble
            key={index}
            type={msg.type}
            content={msg.content}
            timestamp={msg.timestamp}
            summarized_citations={msg.summarized_citations}
            citationValidation={msg.citationValidation}
            isStreaming={msg.isStreaming}
          />
        ))}
        <div ref={messagesEndRef} />
      </div>
    </div>
  );
};

export default ChatWindow;
