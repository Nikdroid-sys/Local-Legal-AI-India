import React, { useState } from 'react';
import { motion } from 'framer-motion';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import Citation from './Citation';
import './MessageBubble.css';

interface SummarizedCitation {
  source_type: string;
  title: string;
  court: string | null;
  citation: string;
  pinpoint: string;
  principle: string;
  abridged_quote: string;
}

interface MessageBubbleProps {
  type: 'user' | 'bot' | 'system';
  content: any;
  timestamp: string;
  summarized_citations?: SummarizedCitation[];
  citationValidation?: { is_valid: boolean; message: string };
  isStreaming?: boolean;
  attachments?: File[];
  plan?: string;
  useStreaming?: boolean;
}

const MessageBubble: React.FC<MessageBubbleProps> = ({
  type,
  content,
  timestamp,
  summarized_citations,
  citationValidation,
  isStreaming = false,
  attachments,
  plan,
  useStreaming,
}) => {
  const [isExpanded, setIsExpanded] = useState(false);

  const renderCollapsed = () => {
    if (!summarized_citations || summarized_citations.length === 0) return null;
    return (
      <button className="citation-toggle" onClick={() => setIsExpanded(true)}>
        Show {summarized_citations.length} Sources
      </button>
    );
  };

  const renderExpanded = () => {
    if (!summarized_citations || summarized_citations.length === 0) return null;
    return (
      <div className="citation-expanded">
        <button className="citation-toggle" onClick={() => setIsExpanded(false)}>Collapse Sources</button>
        {summarized_citations.map((c, i) => (
          <Citation key={i} citation={c} />
        ))}
      </div>
    );
  };

  const components = {
    h1: ({node, ...props}: {node: any, [key: string]: any}) => <h1 className="markdown-h1" {...props} />,
    h2: ({node, ...props}: {node: any, [key: string]: any}) => <h2 className="markdown-h2" {...props} />,
    h3: ({node, ...props}: {node: any, [key: string]: any}) => <h3 className="markdown-h3" {...props} />,
    h4: ({node, ...props}: {node: any, [key: string]: any}) => <h4 className="markdown-h4" {...props} />,
    h5: ({node, ...props}: {node: any, [key: string]: any}) => <h5 className="markdown-h5" {...props} />,
    h6: ({node, ...props}: {node: any, [key: string]: any}) => <h6 className="markdown-h6" {...props} />,
    p: ({node, ...props}: {node: any, [key: string]: any}) => <p className="markdown-p" {...props} />,
    ul: ({node, ...props}: {node: any, [key: string]: any}) => <ul className="markdown-ul" {...props} />,
    ol: ({node, ...props}: {node: any, [key: string]: any}) => <ol className="markdown-ol" {...props} />,
    li: ({node, ...props}: {node: any, [key: string]: any}) => <li className="markdown-li" {...props} />,
    blockquote: ({node, ...props}: {node: any, [key: string]: any}) => <blockquote className="markdown-blockquote" {...props} />,
    code: ({node, ...props}: {node: any, [key: string]: any}) => <code className="markdown-code" {...props} />,
    pre: ({node, ...props}: {node: any, [key: string]: any}) => <pre className="markdown-pre" {...props} />,
  };

  const renderContent = () => {
    if (typeof content === 'string') {
      return <ReactMarkdown components={components} remarkPlugins={[remarkGfm]}>{content}</ReactMarkdown>;
    }
    // Content can be JSX for search results, so render it directly
    return <>{content}</>;
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -20 }}
      transition={{ duration: 0.3 }}
      className={`message-bubble ${type}`}
    >
      <div className="message-header">
        <span className="message-sender">
          {type === 'user' ? 'You' : type === 'bot' ? 'Bot' : 'System'}
        </span>
        <span className="message-timestamp">{timestamp}</span>
      </div>
      <div className="message-content">
        {renderContent()}
        {isStreaming && content.length === 0 && (
          <div className="streaming-indicator">
            <span></span>
            <span></span>
            <span></span>
          </div>
        )}
      </div>
      
      {type === 'bot' && summarized_citations && summarized_citations.length > 0 && (
        <div className="citations-container">
          {isExpanded ? renderExpanded() : renderCollapsed()}
        </div>
      )}

      {type === 'user' && (
        <div className="message-details">
          {plan && <p>Plan: {plan}</p>}
          {useStreaming && <p>Streaming: Yes</p>}
          {attachments && attachments.length > 0 && (
            <p>Attachments: {attachments.map(f => f.name).join(', ')}</p>
          )}
        </div>
      )}
      
      {citationValidation && (
        <div className={`message-citation-validation ${citationValidation.is_valid ? 'valid' : 'invalid'}`}>
          <h4>Citation Validation:</h4>
          <p>{citationValidation.message}</p>
        </div>
      )}
    </motion.div>
  );
};

export default MessageBubble;