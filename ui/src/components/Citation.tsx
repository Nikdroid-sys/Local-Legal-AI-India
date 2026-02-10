import React from 'react';
import './Citation.css';

interface SummarizedCitation {
  source_type: string;
  title: string;
  court: string | null;
  citation: string;
  pinpoint: string;
  principle: string;
  abridged_quote: string;
}

interface CitationProps {
  citation: SummarizedCitation;
}

const Citation: React.FC<CitationProps> = ({ citation }) => {
  return (
    <div className="citation-item">
      <h4 className="citation-title">{citation.title} {citation.pinpoint}</h4>
      {citation.source_type === 'case_law' && <p className="citation-meta">{citation.citation} ({citation.court})</p>}
      <div className="citation-details">
        <h5>Principle</h5>
        <p>{citation.principle}</p>
        <h5>Quote</h5>
        <blockquote>"{citation.abridged_quote}"</blockquote>
      </div>
    </div>
  );
};

export default Citation;
