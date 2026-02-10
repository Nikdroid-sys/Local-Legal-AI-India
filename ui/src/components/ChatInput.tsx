import React, { useState, useRef, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { List, Paperclip, Send, X } from 'lucide-react';
import './ChatInput.css';

interface ChatInputProps {
  onSendMessage: (message: string, attachments: File[], plan?: string, isStreaming?: boolean) => void;
  onSearch: (query: string) => void;
  loading: boolean;
}

const ChatInput: React.FC<ChatInputProps> = ({ onSendMessage, onSearch, loading }) => {
  const [inputText, setInputText] = useState<string>('');
  const [selectedPlan, setSelectedPlan] = useState<string>('Legal Reasoning');
  const [attachments, setAttachments] = useState<File[]>([]);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [showPlanDropdown, setShowPlanDropdown] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setInputText(e.target.value);
  };

  const handleAttachFileClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      setAttachments([e.target.files[0]]);
    }
  };

  const handleRemoveAttachment = () => {
    setAttachments([]);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (loading || (!inputText.trim() && attachments.length === 0)) return;

    if (inputText.toLowerCase().startsWith('/search ')) {
      onSearch(inputText.substring('/search '.length).trim());
    } else {
      onSendMessage(inputText, attachments, selectedPlan, true);
    }
    setInputText('');
    setAttachments([]);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target as Node)) {
        setShowPlanDropdown(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  return (
    <form className="chat-input-form" onSubmit={handleSubmit}>
      {attachments.length > 0 && (
        <div className="attachment-preview">
          <span>{attachments[0].name}</span>
          <button type="button" onClick={handleRemoveAttachment} className="remove-attachment-button">
            <X size={16} />
          </button>
        </div>
      )}
      <div className="chat-input-bar">
        <div ref={dropdownRef}>
            <button type="button" className="input-icon-button" onClick={() => setShowPlanDropdown(!showPlanDropdown)} disabled={loading} aria-label="Select Plan">
              <List size={20} />
            </button>
            <AnimatePresence>
                {showPlanDropdown && (
                    <motion.div
                        className="plan-dropdown"
                        initial={{ opacity: 0, y: 10, scale: 0.95 }}
                        animate={{ opacity: 1, y: 0, scale: 1 }}
                        exit={{ opacity: 0, y: 10, scale: 0.95 }}
                        transition={{ duration: 0.2, ease: 'easeOut' }}
                    >
                        <button type="button" className={selectedPlan === 'Legal Reasoning' ? 'active' : ''} onClick={() => { setSelectedPlan('Legal Reasoning'); setShowPlanDropdown(false); }}>Legal Reasoning</button>
                        <button type="button" className={selectedPlan === 'Drafting' ? 'active' : ''} onClick={() => { setSelectedPlan('Drafting'); setShowPlanDropdown(false); }}>Drafting</button>
                    </motion.div>
                )}
            </AnimatePresence>
        </div>

        <button type="button" className="input-icon-button" onClick={handleAttachFileClick} disabled={loading} aria-label="Attach Document">
          <Paperclip size={20} />
        </button>
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileChange}
          style={{ display: 'none' }}
          accept="application/pdf,image/*,.docx,.txt"
          disabled={loading}
        />

        <input
          type="text"
          value={inputText}
          onChange={handleInputChange}
          placeholder="Ask a legal question or attach a file..."
          disabled={loading}
          className="text-input"
        />

        <button type="submit" disabled={loading || (!inputText.trim() && attachments.length === 0)} className="send-button" aria-label="Send">
            <Send size={20} />
        </button>
      </div>
    </form>
  );
};

export default ChatInput;